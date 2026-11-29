from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import sys

os.environ["MPLBACKEND"] = "Agg"

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results/expanded_groups_v2_run2_verified"
DEFAULT_OUTPUT = ROOT / "results/consistency_fluency"
MODEL_ID = "gpt2-xl"
MODEL_REVISION = "15ea56dee5df4983c59b2538573817e1667135e2"
ROME_COMMIT = "0874014cd9837e4365f3e6f3c71400ef11509e04"
SEED_BASE = 32
MAX_NEW_TOKENS = 100
TOKEN_RE = re.compile(r"[\w]+(?:['’][\w]+)*", flags=re.UNICODE)


def read_json(path: Path):
    def reject(value):
        raise ValueError(f"Nonfinite JSON constant in {path}: {value}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def csv_write(path: Path, header, rows):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prompt_pair(eval_row):
    """Return strict target-new success and its log-probability margin.

    The stored target values are mean token NLLs. Lower NLL is better.
    margin = old-answer NLL - new-answer NLL, so positive favors the edit.
    """
    new_nll = float(eval_row["target_new"])
    old_nll = float(eval_row["target_true"])
    if not math.isfinite(new_nll) or not math.isfinite(old_nll):
        raise ValueError("Nonfinite target NLL")
    return new_nll < old_nll, old_nll - new_nll


def load_verified_results(results_dir: Path):
    summary_path = results_dir / "summary_141.json"
    require(summary_path.exists(), f"Missing {summary_path}")
    summary = read_json(summary_path)
    require(summary.get("verified") is True, "Input summary is not marked verified")
    require(summary.get("complete_all_groups") is True, "Input result folder is incomplete")
    require(summary.get("num_groups") == 141 and summary.get("num_group_orders") == 282,
            "Expected the complete 141-group, both-orders result set")
    result_paths = sorted(results_dir.glob("group_*_*.json"))
    require(len(result_paths) == 282, f"Expected 282 group/order JSONs, found {len(result_paths)}")
    results = {}
    for path in result_paths:
        result = read_json(path)
        group_id, order = result["group"]["group_id"], result["order"]
        require(order in ("forward", "reverse"), f"Unexpected order in {path.name}")
        key = (group_id, order)
        require(key not in results, f"Duplicate result {key}")
        results[key] = result
    require(len(results) == 282, "Missing or duplicate group/order results")
    return summary, results


def consistency_analysis(results_dir: Path, output_dir: Path):
    _, results = load_verified_results(results_dir)
    fact_rows = []
    leakage_rows = []
    group_rows = []

    for (group_id, order), result in sorted(results.items()):
        group = result["group"]
        case_ids = group["case_ids"]
        edit_order = result["edit_order"]
        stages = result["stages"]
        final = stages[-1]["evaluations"]
        group_rewrite_ok = True
        group_all_paraphrase_ok = True

        for case_id in case_ids:
            case_key = str(case_id)
            evaluation = final[case_key]
            rewrite_scores = [prompt_pair(row) for row in evaluation["rewrite_prompts_probs"]]
            paraphrase_scores = [prompt_pair(row) for row in evaluation["paraphrase_prompts_probs"]]
            rewrite_ok = bool(rewrite_scores) and all(ok for ok, _ in rewrite_scores)
            paraphrase_ok = bool(paraphrase_scores) and all(ok for ok, _ in paraphrase_scores)
            group_rewrite_ok = group_rewrite_ok and rewrite_ok
            group_all_paraphrase_ok = group_all_paraphrase_ok and paraphrase_ok
            rewrite_margin = sum(m for _, m in rewrite_scores) / len(rewrite_scores) if rewrite_scores else None
            para_margin = sum(m for _, m in paraphrase_scores) / len(paraphrase_scores) if paraphrase_scores else None
            requested = result["facts"][case_key]["requested_rewrite"]
            fact_rows.append({
                "group_id": group_id,
                "subject": group["subject"],
                "order": order,
                "case_id": case_id,
                "relation_id": requested.get("relation_id"),
                "target_old": requested["target_true"]["str"],
                "target_new": requested["target_new"]["str"],
                "final_rewrite_prompts_all_favor_new": rewrite_ok,
                "final_rewrite_mean_margin_old_minus_new_nll": rewrite_margin,
                "final_paraphrase_prompts_all_favor_new": paraphrase_ok,
                "final_paraphrase_mean_margin_old_minus_new_nll": para_margin,
            })

        group_rows.append({
            "group_id": group_id,
            "subject": group["subject"],
            "order": order,
            "n_edits": len(case_ids),
            "pair_labels": json.dumps(group.get("pair_labels", []), ensure_ascii=False),
            "all_linked_rewrite_answers_favor_new": group_rewrite_ok,
            "all_linked_paraphrases_favor_new": group_all_paraphrase_ok,
            "recorded_all_edits_hold": result["retention"]["all_edits_hold"],
            "completed_at_utc": result.get("completed_at_utc"),
        })

        baseline = stages[0]["evaluations"]
        for stage_index, stage in enumerate(stages[1:], start=1):
            applied = set(stage["applied_case_ids"])
            for case_id in case_ids:
                if case_id in applied:
                    continue
                case_key = str(case_id)
                before_rows = baseline[case_key]["rewrite_prompts_probs"]
                after_rows = stage["evaluations"][case_key]["rewrite_prompts_probs"]
                if len(before_rows) != len(after_rows):
                    raise ValueError(f"Rewrite prompt count changed for {group_id}/{case_id}")
                for prompt_index, (before, after) in enumerate(zip(before_rows, after_rows)):
                    before_ok, before_margin = prompt_pair(before)
                    after_ok, after_margin = prompt_pair(after)
                    leakage_rows.append({
                        "group_id": group_id,
                        "subject": group["subject"],
                        "order": order,
                        "stage": stage_index,
                        "applied_case_ids": ",".join(map(str, stage["applied_case_ids"])),
                        "unedited_case_id": case_id,
                        "relation_id": result["facts"][case_key]["requested_rewrite"].get("relation_id"),
                        "prompt_index": prompt_index,
                        "prompt": after["prompt"],
                        "baseline_favors_new": before_ok,
                        "after_other_edits_favors_new": after_ok,
                        "old_to_new_answer_flip": (not before_ok) and after_ok,
                        "margin_before_old_minus_new_nll": before_margin,
                        "margin_after_old_minus_new_nll": after_margin,
                        "margin_shift_toward_new": after_margin - before_margin,
                    })

    csv_write(output_dir / "linked_answer_consistency.csv", [
        "group_id", "subject", "order", "case_id", "relation_id", "target_old", "target_new",
        "final_rewrite_prompts_all_favor_new", "final_rewrite_mean_margin_old_minus_new_nll",
        "final_paraphrase_prompts_all_favor_new", "final_paraphrase_mean_margin_old_minus_new_nll",
    ], fact_rows)
    csv_write(output_dir / "cross_edit_leakage.csv", [
        "group_id", "subject", "order", "stage", "applied_case_ids", "unedited_case_id", "relation_id",
        "prompt_index", "prompt", "baseline_favors_new", "after_other_edits_favors_new",
        "old_to_new_answer_flip", "margin_before_old_minus_new_nll", "margin_after_old_minus_new_nll",
        "margin_shift_toward_new",
    ], leakage_rows)
    csv_write(output_dir / "group_consistency.csv", [
        "group_id", "subject", "order", "n_edits", "pair_labels", "all_linked_rewrite_answers_favor_new",
        "all_linked_paraphrases_favor_new", "recorded_all_edits_hold", "completed_at_utc",
    ], group_rows)

    flips = sum(bool(row["old_to_new_answer_flip"]) for row in leakage_rows)
    baseline_old = sum(not bool(row["baseline_favors_new"]) for row in leakage_rows)
    per_order = {}
    for order in ("forward", "reverse"):
        order_groups = [row for row in group_rows if row["order"] == order]
        order_leakage = [row for row in leakage_rows if row["order"] == order]
        order_flips = sum(bool(row["old_to_new_answer_flip"]) for row in order_leakage)
        order_baseline_old = sum(not bool(row["baseline_favors_new"]) for row in order_leakage)
        if order_groups:
            per_order[order] = {
                "num_group_orders": len(order_groups),
                "all_linked_rewrite_answers_favor_new_count": sum(bool(r["all_linked_rewrite_answers_favor_new"]) for r in order_groups),
                "all_linked_rewrite_answers_favor_new_rate": sum(bool(r["all_linked_rewrite_answers_favor_new"]) for r in order_groups) / len(order_groups),
                "all_linked_paraphrases_favor_new_count": sum(bool(r["all_linked_paraphrases_favor_new"]) for r in order_groups),
                "all_linked_paraphrases_favor_new_rate": sum(bool(r["all_linked_paraphrases_favor_new"]) for r in order_groups) / len(order_groups),
                "cross_edit_prompt_opportunities": len(order_leakage),
                "baseline_prompts_favoring_old": order_baseline_old,
                "cross_edit_old_to_new_answer_flip_count": order_flips,
                "cross_edit_flip_rate_given_baseline_favors_old": order_flips / order_baseline_old if order_baseline_old else None,
            }
    summary = {
        "schema": 1,
        "input_results": str(results_dir),
        "num_sequences": len(group_rows),
        "num_groups": len({row["group_id"] for row in group_rows}),
        "consistency_definition": (
            "A linked answer is retained when its saved rewrite-prompt target-new mean NLL is strictly lower "
            "than target-true mean NLL after the full edit sequence. Paraphrase retention is reported separately."
        ),
        "cross_edit_leakage_definition": (
            "For a fact not yet edited, a leakage flip occurs when its rewrite prompt favors target_true at "
            "the unedited baseline but favors target_new after another linked fact is edited. NLL margin shifts "
            "are also reported; this is a prompt-level proxy, not a semantic judgment of free text."
        ),
        "all_linked_rewrite_answers_favor_new_count": sum(bool(r["all_linked_rewrite_answers_favor_new"]) for r in group_rows),
        "all_linked_rewrite_answers_favor_new_rate": sum(bool(r["all_linked_rewrite_answers_favor_new"]) for r in group_rows) / len(group_rows),
        "all_linked_paraphrases_favor_new_count": sum(bool(r["all_linked_paraphrases_favor_new"]) for r in group_rows),
        "all_linked_paraphrases_favor_new_rate": sum(bool(r["all_linked_paraphrases_favor_new"]) for r in group_rows) / len(group_rows),
        "cross_edit_unedited_rewrite_prompt_count": len(leakage_rows),
        "cross_edit_baseline_prompts_favoring_old_count": baseline_old,
        "cross_edit_old_to_new_answer_flip_count": flips,
        "cross_edit_old_to_new_answer_flip_rate": flips / len(leakage_rows) if leakage_rows else None,
        "cross_edit_old_to_new_answer_flip_rate_given_baseline_favors_old": flips / baseline_old if baseline_old else None,
        "by_order": per_order,
        "note": "These metrics use saved target likelihoods; they do not claim human-rated or free-generation logical consistency.",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(output_dir / "consistency_summary.json", summary)
    return summary


def ngram_entropy(texts, n):
    counts = Counter()
    total = 0
    for text in texts:
        tokens = TOKEN_RE.findall(text.lower())
        grams = [tuple(tokens[i:i+n]) for i in range(max(0, len(tokens)-n+1))]
        counts.update(grams)
        total += len(grams)
    if total == 0:
        return 0.0
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def entropy_row(texts):
    h2 = ngram_entropy(texts, 2)
    h3 = ngram_entropy(texts, 3)
    return {
        "num_generations": len(texts),
        "bigram_entropy_bits": h2,
        "trigram_entropy_bits": h3,
        "generation_entropy_bits": (h2 + 2.0 * h3) / 3.0,
    }


def get_generation_prompts(record):
    subject = record["requested_rewrite"]["subject"]
    prompts = record.get("generation_prompts")
    require(isinstance(prompts, list) and bool(prompts),
            f"CounterFact case {record.get('case_id')} has no generation_prompts")
    out = []
    for item in prompts:
        if isinstance(item, dict):
            prompt = item.get("prompt")
        else:
            prompt = item
        require(isinstance(prompt, str) and bool(prompt.strip()), "Invalid generation prompt")
        if "{}" in prompt:
            prompt = prompt.format(subject)
        out.append(prompt)
    return out


def generate_continuation(model, tokenizer, prompt, torch):
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"].to(model.device)
    max_positions = getattr(model.config, "n_positions", None) or getattr(model.config, "max_position_embeddings", 1024)
    available = max_positions - MAX_NEW_TOKENS
    was_truncated = input_ids.shape[1] > available
    if was_truncated:
        input_ids = input_ids[:, -available:]
    attention_mask = torch.ones_like(input_ids)
    prompt_length = input_ids.shape[1]
    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            do_sample=False,
            num_beams=1,
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    continuation = tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True)
    return continuation, was_truncated


def generation_prompts_for_group(group, records):
    result = []
    for case_id in group["case_ids"]:
        for index, prompt in enumerate(get_generation_prompts(records[case_id])):
            result.append({"case_id": case_id, "prompt_index": index, "prompt": prompt})
    return result


def generate_state(model, tokenizer, prompts, torch):
    rows = []
    for row in prompts:
        text, truncated = generate_continuation(model, tokenizer, row["prompt"], torch)
        rows.append({**row, "continuation": text, "prompt_truncated_left": truncated})
    return rows


def fluency_generation(results_dir: Path, output_dir: Path, limit: int):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    require(torch.cuda.is_available(), "--generate-fluency requires a CUDA GPU runtime (run in Colab with GPU)")
    vendor = ROOT / "vendor/rome"
    require((vendor / ".git").exists(), "Run `python3 scripts/setup.py` first; vendor/rome is missing")
    sys.path.insert(0, str(vendor))
    os.chdir(vendor)
    commit = __import__("subprocess").check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    require(commit == ROME_COMMIT, "Pinned ROME commit mismatch")

    from dsets import CounterFactDataset
    from rome import ROMEHyperParams, apply_rome_to_model
    import rome.rome_main as rome_main
    from util import nethook
    from util.globals import DATA_DIR, STATS_DIR, REMOTE_ROOT_URL

    _, saved_results = load_verified_results(results_dir)
    source_manifest = read_json(results_dir / "manifest.json")
    groups = read_json(results_dir / "groups.json")
    require(isinstance(groups, list) and len(groups) == 141, "Expected 141 verified groups")
    require(groups == source_manifest.get("groups"), "Group list differs from the verified run manifest")
    require(1 <= limit <= len(groups), "--limit must be between 1 and 141")
    records_list = list(CounterFactDataset(DATA_DIR))
    records = {row["case_id"]: row for row in records_list}
    require(len(records) == len(records_list), "Duplicate case_id in CounterFact")
    required_ids = {cid for group in groups[:limit] for cid in group["case_ids"]}
    require(required_ids.issubset(records), "A group case ID is missing from CounterFact")

    manifest_path = results_dir / "manifest.json"
    source_manifest = read_json(manifest_path)
    require(source_manifest.get("rome_commit") == ROME_COMMIT, "Result archive uses another ROME commit")
    require(source_manifest.get("model_revision") == MODEL_REVISION, "Result archive uses another GPT-2 XL revision")
    contexts = read_json(ROOT / "results/multi_pilot/context_templates.json")
    contexts_hash = hashlib.sha256(json.dumps(contexts, sort_keys=True, allow_nan=False).encode()).hexdigest()
    require(contexts_hash == source_manifest.get("context_templates_sha256"),
            "Archived context templates do not match the verified run manifest")
    rome_main.CONTEXT_TEMPLATES_CACHE = contexts

    hp_path = Path("hparams/ROME/gpt2-xl.json")
    hparams = ROMEHyperParams.from_json(hp_path)
    require(list(hparams.layers) == [17], "Expected the project’s layer-17 ROME configuration")

    stats_rel = "gpt2-xl/wikipedia_stats/transformer.h.17.mlp.c_proj_float32_mom2_100000.npz"
    stats_path = Path(STATS_DIR) / stats_rel
    if not stats_path.exists():
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        temp = stats_path.with_suffix(".download")
        torch.hub.download_url_to_file(f"{REMOTE_ROOT_URL}/data/stats/{stats_rel}", temp)
        with np.load(temp, allow_pickle=False) as loaded:
            require(bool(loaded.files), "Downloaded covariance archive is empty")
        temp.replace(stats_path)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.float32,
        attn_implementation="eager", use_safetensors=True,
    ).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    model.requires_grad_(False)

    weights = {
        f"{hparams.rewrite_module_tmp.format(layer)}.weight":
        nethook.get_parameter(model, f"{hparams.rewrite_module_tmp.format(layer)}.weight")
        for layer in hparams.layers
    }
    originals = {name: value.detach().cpu().clone() for name, value in weights.items()}

    def reset():
        with torch.no_grad():
            for name, value in weights.items():
                value.copy_(originals[name].to(value.device))
        for name, value in weights.items():
            require(torch.equal(value.detach().cpu(), originals[name]), f"Failed to restore {name}")

    fluency_dir = output_dir / "generations"
    fluency_dir.mkdir(parents=True, exist_ok=True)
    source_run_key = next(iter(saved_results.values()))["run_key"]
    settings = {
        "schema": 1,
        "source_result_run_key": source_run_key,
        "rome_commit": commit,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dtype": "float32",
        "hparams": read_json(hp_path),
        "context_templates_sha256": contexts_hash,
        "generation_prompt_source": "CounterFact generation_prompts; all prompts for each group fact",
        "decoding": {"method": "greedy", "do_sample": False, "max_new_tokens": MAX_NEW_TOKENS},
        "entropy_tokenization": "lowercased Unicode word tokens matched by TOKEN_RE; continuations only",
        "generation_entropy": "(bigram_entropy + 2 * trigram_entropy) / 3; each continuation is a separate sequence",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "limit_groups": limit,
    }
    run_manifest = output_dir / "generation_manifest.json"
    if run_manifest.exists():
        require(read_json(run_manifest) == settings, "Generation configuration changed; use a new output folder")
    else:
        atomic_json(run_manifest, settings)

    fluency_rows = []
    for group_index, group in enumerate(groups[:limit], 1):
        group_id = group["group_id"]
        prompts = generation_prompts_for_group(group, records)
        pre_path = fluency_dir / f"{group_id}_pre.json"
        if pre_path.exists():
            pre = read_json(pre_path)
            require(pre["prompts"] == prompts, f"Baseline prompt mismatch in {pre_path.name}")
        else:
            reset()
            pre_generations = generate_state(model, tokenizer, prompts, torch)
            pre = {"group": group, "state": "unedited", "prompts": prompts, "generations": pre_generations,
                   "entropy": entropy_row([row["continuation"] for row in pre_generations])}
            atomic_json(pre_path, pre)

        for order in ("forward", "reverse"):
            result = saved_results[(group_id, order)]
            post_path = fluency_dir / f"{group_id}_{order}_post.json"
            if post_path.exists():
                post = read_json(post_path)
                require(post["edit_order"] == result["edit_order"] and post["prompts"] == prompts,
                        f"Post-edit configuration mismatch in {post_path.name}")
            else:
                reset()
                try:
                    for case_id in result["edit_order"]:
                        random.seed(SEED_BASE + case_id)
                        np.random.seed(SEED_BASE + case_id)
                        torch.manual_seed(SEED_BASE + case_id)
                        torch.cuda.manual_seed_all(SEED_BASE + case_id)
                        apply_rome_to_model(model, tokenizer, [records[case_id]["requested_rewrite"]],
                                            hparams, copy=False, return_orig_weights=False)
                    post_generations = generate_state(model, tokenizer, prompts, torch)
                    post = {"group": group, "state": "after_all_edits", "order": order,
                            "edit_order": result["edit_order"], "prompts": prompts,
                            "generations": post_generations,
                            "entropy": entropy_row([row["continuation"] for row in post_generations])}
                    atomic_json(post_path, post)
                finally:
                    reset()

            before_e = pre["entropy"]
            after_e = post["entropy"]
            fluency_rows.append({
                "group_id": group_id,
                "subject": group["subject"],
                "order": order,
                "n_edits": len(group["case_ids"]),
                "num_generations": before_e["num_generations"],
                "pre_bigram_entropy_bits": before_e["bigram_entropy_bits"],
                "post_bigram_entropy_bits": after_e["bigram_entropy_bits"],
                "delta_bigram_entropy_bits": after_e["bigram_entropy_bits"] - before_e["bigram_entropy_bits"],
                "pre_trigram_entropy_bits": before_e["trigram_entropy_bits"],
                "post_trigram_entropy_bits": after_e["trigram_entropy_bits"],
                "delta_trigram_entropy_bits": after_e["trigram_entropy_bits"] - before_e["trigram_entropy_bits"],
                "pre_generation_entropy_bits": before_e["generation_entropy_bits"],
                "post_generation_entropy_bits": after_e["generation_entropy_bits"],
                "delta_generation_entropy_bits": after_e["generation_entropy_bits"] - before_e["generation_entropy_bits"],
            })
        print(f"Fluency complete {group_index}/{limit}: {group_id}", flush=True)

    reset()
    csv_write(output_dir / "fluency_by_group_order.csv", [
        "group_id", "subject", "order", "n_edits", "num_generations", "pre_bigram_entropy_bits",
        "post_bigram_entropy_bits", "delta_bigram_entropy_bits", "pre_trigram_entropy_bits",
        "post_trigram_entropy_bits", "delta_trigram_entropy_bits", "pre_generation_entropy_bits",
        "post_generation_entropy_bits", "delta_generation_entropy_bits",
    ], fluency_rows)
    by_order = {}
    for order in ("forward", "reverse"):
        rows = [row for row in fluency_rows if row["order"] == order]
        if rows:
            by_order[order] = {
                key: sum(float(row[key]) for row in rows) / len(rows)
                for key in ("pre_bigram_entropy_bits", "post_bigram_entropy_bits", "delta_bigram_entropy_bits",
                            "pre_trigram_entropy_bits", "post_trigram_entropy_bits", "delta_trigram_entropy_bits",
                            "pre_generation_entropy_bits", "post_generation_entropy_bits", "delta_generation_entropy_bits")
            }
            by_order[order]["num_groups"] = len(rows)
    atomic_json(output_dir / "fluency_summary.json", {
        "schema": 1,
        "source_result_run_key": source_run_key,
        "num_group_orders": len(fluency_rows),
        "order_summaries_equal_weighted_by_group": by_order,
        "generation_settings": settings,
        "interpretation": "Positive entropy delta means more n-gram diversity under this fixed greedy-generation protocol; it is not by itself a human fluency judgment.",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS,
                        help="Verified multi-edit result folder")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Output folder")
    parser.add_argument("--generate-fluency", action="store_true",
                        help="Replay groups on GPU and generate before/after continuations")
    parser.add_argument("--limit", type=int, default=141,
                        help="Number of groups to run for fluency generation (1..141)")
    args = parser.parse_args()
    results_dir = args.results.resolve()
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = consistency_analysis(results_dir, output_dir)
    print(json.dumps(summary, indent=2), flush=True)
    if args.generate_fluency:
        fluency_generation(results_dir, output_dir, args.limit)
        print("fluency generation and summaries saved.", flush=True)


if __name__ == "__main__":
    main()