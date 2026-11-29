# Consistency and generation fluency results

## Completeness and validation

The submitted generation ZIP contains all 423 expected JSON checkpoints: an unedited baseline, a forward edited state, and a reverse edited state for each of 141 groups. There are 282 edited group/order observations and 9,360 generated continuations including baselines. Group identities, prompt alignment, edit orders and row counts passed validation. Recomputed bigram, trigram and weighted entropy agree with every saved score (maximum absolute difference 9.1e-14 bits).

The charts, CSV and JSON summaries were computed directly from these checkpoints. No further model generation is needed for these outputs.

## Generation entropy

Each group contributes equal weight within an order. For each state, entropy is computed over lowercased word n-grams pooled across that group's continuations, without crossing continuation boundaries. Weighted entropy is H = (H2 + 2 H3) / 3. Changes below are after minus before.

| Measure (bits) | Unedited baseline | Forward after edits | Reverse after edits |
| --- | ---: | ---: | ---: |
| Bigram entropy | 6.8585 | 5.8597 | 5.9069 |
| Trigram entropy | 7.1883 | 6.1914 | 6.2453 |
| Weighted entropy | 7.0784 | 6.0809 | 6.1325 |
| Weighted entropy change | — | -0.9975 | -0.9459 |

Weighted entropy decreased in 105/141 forward observations (74.5%) and 99/141 reverse observations (70.2%). Across both orders this is 204/282 (72.3%). The two orders share groups and baselines; the 282 observations must not be treated as 282 independent groups. Reverse order has a descriptively smaller mean entropy decrease, by 0.0516 bits. No statistical significance claim is made.

These results support a decrease in generated n-gram diversity under the recorded procedure. They do not establish a grammar or human fluency score, nor guarantee factual correctness. Inspect paired baseline and edited text before attributing particular repetitive passages to editing.

## Previously completed consistency analysis

These metrics come from the original verified project result JSONs analyzed earlier, not from the generation-only ZIP. Copies of those earlier derived tables are included for convenience.

| Likelihood-based measure | Forward | Reverse | Combined |
| --- | ---: | ---: | ---: |
| All linked rewrite prompts favor new targets | 93/141 (66.0%) | 99/141 (70.2%) | 192/282 (68.1%) |
| All linked paraphrase prompts favor new targets | 69/141 (48.9%) | 77/141 (54.6%) | 146/282 (51.8%) |
| Cross-edit old-to-new flips among baseline-old prompts | 48/179 (26.8%) | 55/185 (29.7%) | 103/364 (28.3%) |

A target is favored when its mean token negative log likelihood is strictly lower than the competing target's. The first two measures require success for every corresponding prompt in a group/order observation. Cross-edit flips examine not-yet-edited linked facts. This is an interference proxy, not a human assessment of logical contradiction. Among all 420 eligible prompt opportunities, the same 103 flips give 24.5%; 28.3% uses only the 364 baseline-old opportunities.

## Interpretation for the report

On 141 linked-fact groups evaluated in both edit orders, all linked rewrite targets were retained in 68.1% of group/order observations, while all paraphrase targets were retained in 51.8%. In the generation evaluation, mean weighted bigram/trigram entropy fell from 7.078 bits before editing to 6.081 bits after forward editing and 6.133 bits after reverse editing. Entropy decreased in 72.3% of edited observations. Together, the results indicate incomplete linked-target retention and reduced generation diversity under this evaluation procedure. These measures are proxies and do not constitute human ratings of semantic consistency or grammatical fluency.

## Limitations and provenance

- The checkpoint archive contains no generation manifests. The exact model revision, hardware, decoding settings and cross-session configuration cannot be independently verified from this ZIP alone. Keep the original generation manifests from Drive with the final submission.
- The baseline prompt lists contain 3,120 slots across groups but only 879 unique prompt texts when counted separately within each group. Thus 2,241 slots repeat prompt texts. These duplicates remain in the original metric and its weighting; generated slots are not independent samples.
- The procedure used in the supplied script is deterministic greedy generation. Findings apply to that procedure; other decoding settings were not assessed here.
- Entropy can vary with vocabulary, response length and content as well as repetition. Lower entropy is a diversity finding, not a standalone verdict on fluency.
- The earlier project results and the new generations represent separate analysis inputs. These generation files do not independently verify the previously saved likelihood results.
- Submitted ZIP SHA-256: `04f8a73c05858ca5d38dca7603139ea5cd37bb68296b66a3da4abb3825c93656`.

## Files

- `fluency_by_group_order.csv`: all 282 paired comparisons, including H2, H3 and weighted H.
- `fluency_summary.json`: combined and per-order aggregates.
- `validation.json`: completeness checks, entropy recalculation and source hash.
- `charts/entropy_comparison.png` and `.pdf`: mean before/after comparisons.
- `charts/entropy_paired_groups.png` and `.pdf`: one point per group and order.
- `consistency_summary.json` and consistency CSVs: earlier likelihood analysis.
- `analyze_results.py`: reproduce validation, aggregation and fluency charts from a checkpoint ZIP or directory using Python, NumPy and Matplotlib. No GPU needed.

Reproduce with:

```bash
python analyze_results.py --input /path/to/generations.zip --output /path/to/analysis
```
