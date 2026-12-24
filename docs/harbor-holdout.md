# HarborOps application holdout

HarborOps is a synthetic Python and SQLite dispatch application. A common starter provides the service boundary, transaction handling, and database schema. Each model returns code for 32 missing features across eight modules. In the final application the functions share an execution namespace, so shipping, stock, routing, workflow, and accounting rules can depend on one another.

The [T4 report](../benchmarks/harbor-holdout-t4.md) records the completed comparison and links to the raw evidence.

The evaluator runs six private cases per feature and 12 application scenarios. These exercise JSON commands, inventory rollback, idempotency, transition rules, routing and scheduling, ledger reconciliation, and persistence across a restart. Each model sees the same starter source, feature interfaces, maintainer rules, and feature specifications. The model produces each patch independently with one greedy completion. The benchmark measures bounded implementation and integration on a shared application scaffold. It uses one synthetic application and a single run per arm.

## When the weights update

| Arm | Shared archive input | Rank-4 LoRA writes |
|---|---|---|
| Frozen | Four full windows | Zero |
| Fixed LoRA | Four full windows | Write once at the first fill |
| Full-window LoRA | Four full windows | Write after each fill |

The runner tokenizes a deterministic transcript of historical dispatch notes and fills the selected checkpoint's configured context capacity before opening the next window. CUDA prefill records the actual key–value cache length for every arm and window. Exact token IDs and digests are retained. A common warm-up window initializes both learned arms with the same adapter. Three further full windows precede milestones with 11, 11, and 10 coding tasks.

Each write samples six evenly spaced sequences of 160 tokens from the window that just filled. One next-token optimization step runs per sequence on LoRA factors for query and value projections. The full-window arm carries the updated factors forward, with a fresh optimizer at each rollover. Base parameters stay frozen in training. For inference the runner temporarily merges the active learned delta into the base projections, then restores their original values. Cue and task selection with InfoNCE are studied separately in the [selective coding-agent adapter experiment](selective-agent-weights.md).

The fixed adapter takes six optimization steps from the first window. The full-window adapter takes 24 across all four windows. The comparison therefore includes the effects of additional optimization and access to later history through the adapter.

The archive cache is discarded after each fill. Feature prompts start fresh and contain the same public evidence in every arm. This controls application context and lets the comparison ask whether the archived information helps through weight changes. Both raw prompt hashes and chat-formatted token hashes must match across arms. This design fixes input tokens and thus measures zero input context savings. Generated token counts and generation GPU time can still differ. Full-archive prefill, application serving, and adapter-write time are recorded separately. Reported GPU serving time covers generation with merging already finished. Reported write time covers optimization, with model loading, merging and file transfer outside these timers.

## Reproduce and verify

```sh
python -m personalization.harbor_study --output-dir runs/harbor-holdout-t4
python -m personalization.harbor_results runs/harbor-holdout-t4/result.json
python -m unittest discover -s tests
```

The runner saves four LoRA checkpoints, raw responses, prompt hashes, accepted patch sources, and pass/fail results for each test. The audit compares the full-window token digests, checks the adapter checkpoint lineage, reparses the original model responses, and executes the three assembled releases again. The unit test suite also runs all 204 checks against a known-good reference release.
