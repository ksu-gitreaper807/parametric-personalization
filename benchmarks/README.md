# Benchmark evidence

The benchmark JSON files contain observed runs on Google Colab. The model and dataset identifiers, hardware, per-case scores, and training metadata are recorded in the files. Some experiments intentionally use only a subset of users or tasks. The source claims in a report apply to the coverage of the corresponding run.

| Artifact | Scope |
| --- | --- |
| [Frozen inference](phase1-t4.json) | One warmed-up response with the pinned frozen checkpoint on a Tesla T4 |
| [Baseline and retrieval validation](phase3-ab-validation.json) | Two arms on the mapping validation task for user-02 |
| [Held-out project demo](phase5-demo.json) | A, B, C, D, and wrong-user LoRA on the systems question for user-02 |
| [Demo report](phase5-demo.md) | Choice scores, runtime measurements, and raw explanations from the held-out project demo |
| [Full comparison](sft-v1-test.json) | 300 matched evaluations over six users, ten tasks, and five arms |
| [Full benchmark tables](sft-v1-test.md) | Audited per-metric scores, paired contrasts, format diagnostics, and resource measurements |
| [Compute, context, and answer quality](compute-context-quality.md) | Paired token budgets, single-forward and full-request costs, and per-user answer quality |
| [Mean-pool imitation](imitation-mean.json) | Generated-adapter inference for two meta-test users |
| [Mean-pool behavior](behavior-mean.json) | Downstream-trained generator on the same two meta-test users |
| [Attention-pool imitation](imitation-attention.json) | Representation comparison on choices for the same two meta-test users |
| [Pairwise preference](preference.json) | SFT plus pairwise loss evaluated on two users from the four-way comparison |
| [Temporal replay](temporal/timeline.json) | 48 evaluations across four snapshots with versioned updates and an external-deletion control |
| [October joint benchmark](compact-october.md) | Compact evidence and revised response instructions, with a paired three-way gate |
| [November joint benchmark](compact-november.md) | Fresh paired comparison using the same response instructions in all arms |
| [Coding-agent selective weights](agent-write-t4.md) | Held-out repository decisions, actual recorded write sets, and a matched InfoNCE ablation |
| [Execution-verified direct writes](outcome-write-t4.md) | Actual test, patch-route, and report checks plus a comparison against retrieval |
| [Fresh execution-verified holdout](outcome-write-fresh-t4.md) | Calibrated write gates, merged serving, and a measured three-way pilot pass |
| [Frequency-weighted action sweep](frequency-sweep-t4.md) | Same-application F1, confusion matrices, warmed inference cost, and a fixed-prompt frequency probe |
| [HarborOps full-context update holdout](harbor-holdout-t4.md) | Exact matched prompts, four native context fills, 32 authored features, and application integration checks |
| [HarborOps selective-write follow-up](harbor-selective-t4.md) | Short-prompt coding with learned maintenance rules, retrieval controls, and policy swapping |
| [HarborOps selective writes on 7B](harbor-selective-l4.md) | Application integration, prompt footprint, and serving cost with the larger coding backbone |
| [Selective-retrieval confirmation](frequency-fallback-t4.md) | Independently held-out action accuracy and timing with retrieval only for concepts without weights |
| [Dose-aware confirmation](frequency-dose-t4.md) | Fresh F1, confusion matrices, inference costs, and same-prompt confidence gains as counts rise |

To reproduce the single-case runs from the repository root:

```sh
python -m personalization.smoke --output runs/phase1-t4.json
python -m personalization.experiment --split validation --arms A B --users user-02 \
  --tasks mapping --output runs/phase3-ab-validation.json
python -m personalization.train --output-dir runs/sft-v1
python -m personalization.experiment --split test --arms A B C D W --users user-02 \
  --tasks project-choice --adapters runs/sft-v1 --output runs/phase5-demo.json
python -m personalization.analysis runs/phase5-demo.json runs/phase5-demo.md
```

The Phase 3 artifact predates constrained scoring and the adapter arms. Reproducing that command now records the additional fields.

Rebuild the full checked-in report from the exported evidence:

```sh
python -m personalization.analysis benchmarks/sft-v1-test.json runs/reproduced-report.md \
  --verify-full data/synthetic-v1.json \
  --comparison "Mean-pool imitation" benchmarks/imitation-mean.json \
  --comparison "Mean-pool behavior" benchmarks/behavior-mean.json \
  --comparison "Attention-pool imitation" benchmarks/imitation-attention.json \
  --comparison "SFT plus pairwise preference" benchmarks/preference.json \
  --temporal benchmarks/temporal/timeline.json
```

Rebuild the compute and quality analysis without a GPU:

```sh
python -m personalization.tradeoffs benchmarks/sft-v1-test.json benchmarks/compute-context-quality.md
```
