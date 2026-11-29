import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TOKEN_RE = re.compile(r"[\w]+(?:['’][\w]+)*", re.UNICODE)
METRICS = ('bigram_entropy_bits', 'trigram_entropy_bits', 'generation_entropy_bits')

def entropy(texts, n):
    counts = Counter()
    for text in texts:
        words = TOKEN_RE.findall(text.lower())
        counts.update(tuple(words[i:i+n]) for i in range(max(0, len(words)-n+1)))
    total = sum(counts.values())
    return -sum((c/total)*math.log2(c/total) for c in counts.values()) if total else 0.0

def load(source):
    entries = []
    if source.is_dir():
        entries = [(str(p), p.read_bytes()) for p in source.rglob('group_*.json') if '__MACOSX' not in p.parts]
    else:
        with zipfile.ZipFile(source) as z:
            entries = [(n,z.read(n)) for n in z.namelist() if re.fullmatch(r'group_\d{3}_(pre|forward_post|reverse_post)\.json',Path(n).name) and '__MACOSX' not in Path(n).parts]
    records = {}
    for name, data in entries:
        name = Path(name).name
        if name in records:
            raise ValueError(f'Duplicate checkpoint filename: {name}')
        records[name] = json.loads(data)
    return records

def run(source, output):
    output.mkdir(parents=True, exist_ok=True)
    (output/'charts').mkdir(exist_ok=True)
    records = load(source)
    expected = {f'group_{i:03d}_{s}.json' for i in range(1,142) for s in ('pre','forward_post','reverse_post')}
    missing, extra = sorted(expected-records.keys()), sorted(records.keys()-expected)
    if missing or extra:
        raise ValueError(f'Missing: {missing}; unexpected: {extra}')
    total_generations = 0
    unique_prompt_slots = 0
    prompt_slots = 0
    max_error = 0.0
    rows = []
    for i in range(1,142):
        group_id = f'group_{i:03d}'
        pre = records[f'{group_id}_pre.json']
        assert pre['state'] == 'unedited', group_id
        prompt_slots += len(pre['prompts'])
        unique_prompt_slots += len({p['prompt'] for p in pre['prompts']})
        for suffix in ('pre','forward_post','reverse_post'):
            obj = records[f'{group_id}_{suffix}.json']
            assert obj['group'] == pre['group'], group_id
            assert obj['group']['group_id'] == group_id, group_id
            assert obj['prompts'] == pre['prompts'], group_id
            assert len(obj['generations']) == len(obj['prompts']) == obj['entropy']['num_generations'], group_id
            for p,g in zip(obj['prompts'],obj['generations']):
                assert all(g[k] == p[k] for k in ('case_id','prompt_index','prompt')), group_id
                assert isinstance(g['continuation'],str), group_id
            if suffix != 'pre':
                order = suffix.removesuffix('_post')
                assert obj['order'] == order and obj['state'] == 'after_all_edits', group_id
                expected_order = pre['group']['case_ids'] if order == 'forward' else pre['group']['case_ids'][::-1]
                assert obj['edit_order'] == expected_order, group_id
            texts = [g['continuation'] for g in obj['generations']]
            h2,h3 = entropy(texts,2),entropy(texts,3)
            for metric,val in zip(METRICS,(h2,h3,(h2+2*h3)/3)):
                saved = obj['entropy'][metric]
                assert math.isfinite(saved), group_id
                max_error = max(max_error,abs(val-saved))
                assert math.isclose(val,saved,abs_tol=1e-9), (group_id,metric,val,saved)
            total_generations += len(texts)
        for order in ('forward','reverse'):
            post = records[f'{group_id}_{order}_post.json']
            row = dict(group_id=group_id,subject=pre['group']['subject'],order=order,n_edits=len(pre['group']['case_ids']),num_generations=pre['entropy']['num_generations'])
            for metric in METRICS:
                row['pre_'+metric] = pre['entropy'][metric]
                row['post_'+metric] = post['entropy'][metric]
                row['delta_'+metric] = post['entropy'][metric]-pre['entropy'][metric]
            rows.append(row)
    with (output/'fluency_by_group_order.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary = {'num_groups':141,'num_group_orders':282,'num_checkpoint_files':len(records),'num_generated_continuations':total_generations,'aggregation':'Each group has equal weight within an order; deltas are post minus pre.','entropy_definition':'(H2 + 2*H3)/3, Unicode lowercase word tokens, n-grams do not cross continuations.','by_order':{}}
    for order in ('forward','reverse','combined'):
        chosen = [r for r in rows if order=='combined' or r['order']==order]
        s = {'num_group_orders':len(chosen)}
        for metric in METRICS:
            for state in ('pre','post','delta'):
                s[f'{state}_{metric}'] = float(np.mean([r[f'{state}_{metric}'] for r in chosen]))
        delta = np.array([r['delta_generation_entropy_bits'] for r in chosen])
        s.update(entropy_decreased_count=int((delta<0).sum()),entropy_increased_count=int((delta>0).sum()),entropy_unchanged_count=int((delta==0).sum()),median_delta_generation_entropy_bits=float(np.median(delta)))
        summary['by_order'][order]=s
    audit = {'expected_checkpoints':423,'observed_checkpoints':len(records),'missing':missing,'unexpected':extra,'group_prompt_order_and_row_checks':'passed','recalculated_entropy_matches_saved':'passed','max_absolute_entropy_error':max_error,'generation_prompt_slots_per_state':prompt_slots,'unique_prompt_texts_summed_within_groups_per_state':unique_prompt_slots,'repeated_prompt_slots_per_state':prompt_slots-unique_prompt_slots,'input_archive_sha256':hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else None,'scope_limit':'The archive includes checkpoints but no run manifests. Model revision, device, decoding settings and exact experimental provenance cannot be independently confirmed from these files alone.'}
    (output/'fluency_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (output/'validation.json').write_text(json.dumps(audit,indent=2)+'\n')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':200})
    colors = ['#8A98AA','#277DA8','#D07A30']
    fig,axs = plt.subplots(1,3,figsize=(12,4.6))
    for ax,metric,title in zip(axs,METRICS,['Bigram entropy (H2)','Trigram entropy (H3)','Weighted entropy (H2 + 2H3) / 3']):
        vals = [summary['by_order']['forward']['pre_'+metric]]+[summary['by_order'][o]['post_'+metric] for o in ('forward','reverse')]
        ax.bar(range(3),vals,color=colors,width=.65)
        ax.set_xticks(range(3),['Before edits','Forward','Reverse'],rotation=15)
        ax.set_ylim(0,max(vals)*1.18)
        ax.set_title(title,fontsize=11)
        ax.set_ylabel('Mean entropy (bits)')
        for j,v in enumerate(vals): ax.text(j,v+.07,f'{v:.3f}',ha='center',fontsize=10)
    fig.suptitle('Generation diversity before and after linked fact edits',fontsize=15)
    fig.text(.5,.015,'141 paired groups per order · Equal weight per group · Entropy measures diversity, not a fluency pass/fail score.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.92))
    for ext in ('png','pdf'): fig.savefig(output/f'charts/entropy_comparison.{ext}')
    plt.close(fig)
    fig,axs = plt.subplots(1,2,figsize=(10,4.8))
    all_vals=[r[s+'_generation_entropy_bits'] for r in rows for s in ('pre','post')]
    lo,hi=min(all_vals)-.25,max(all_vals)+.25
    for ax,order,c in zip(axs,('forward','reverse'),colors[1:]):
        chosen=[r for r in rows if r['order']==order]
        ax.scatter([r['pre_generation_entropy_bits'] for r in chosen],[r['post_generation_entropy_bits'] for r in chosen],s=25,alpha=.6,color=c,edgecolors='none')
        ax.plot([lo,hi],[lo,hi],color='#555555',linestyle='--',linewidth=1)
        ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Before edits (bits)',ylabel='After edits (bits)',title=order.capitalize()+' order')
        ax.set_aspect('equal',adjustable='box')
        ax.text(.04,.96,'Above line: increased diversity\nBelow line: decreased diversity',transform=ax.transAxes,va='top',fontsize=9)
    fig.suptitle('Paired weighted entropy for each group',fontsize=15)
    fig.tight_layout(rect=(0,0,1,.94))
    for ext in ('png','pdf'): fig.savefig(output/f'charts/entropy_paired_groups.{ext}')
    plt.close(fig)
    print(json.dumps({'summary':summary,'validation':audit},indent=2))
    return summary,audit

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.input,args.output)