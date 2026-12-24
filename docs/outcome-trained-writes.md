# Outcome-trained coding-agent writes

The selective adapter pilot kept a useful record and still emitted a command from a training repository. This follow-up separates selection from copying. A learned gate chooses observations using executable counterfactual outcomes. A fresh LoRA then learns the literal actions in those selected observations. The serving model answers without receiving the repository history.

## What executes

Each synthetic project contains a small normalization implementation and a current and legacy unit test suite. Verification replays registered commands with a fixed Python argument vector, in a temporary fixture. Editing the owned path applies a known patch and runs the current tests. Editing the throwaway example leaves the regression in place. Report placement writes a bounded fixture artifact and checks its destination. Workflow order and abstention use explicit fixture contracts. Model-generated command text is matched against the registered catalog before execution.

## Training and controls

The gate sees earlier observation text, relative age, and observed versus inferred provenance. On six training repositories, a record gets a positive target when its proposed action succeeds in the fixture. The contrastive arm ranks useful records ahead of verified failed actions, preferring alternatives for the same task and excluding other successful records from its negatives. Two separate repositories check gate transfer. Four further repositories have unseen command, implementation, and report literals and are held out of gate training.

The literal writer turns each selected historical action into a short question and answer, then updates fresh rank-8 factors on the frozen base. It never uses the held-out evaluation question or its outcome as a writing target. The all-writes baseline also practices stale and unsupported historical actions. The oracle baseline uses outcome labels from the held-out history to diagnose the writer's capacity. The learned deployment arms use neither the oracle's labels nor retrieval at answer time.

Full retrieval is the serving reference. Success requires lower prompt tokens, lower measured request and CUDA generation times, and more successful decisions, with implementation routing and verification preserved. The study keeps one-time labeling, training, and writing costs separate and estimates the request volume needed to amortize them.

## Reproduction

```sh
python -m personalization.outcome_study --output-dir runs/outcome-write-t4
python -m personalization.outcome_results runs/outcome-write-t4/result.json runs/outcome-write-t4/report.md
```

The result audit reruns the bounded action checks and validates prompt hashes, splits, write budgets, and the frozen model digest.

## First held-out run

The [first direct-write run](../benchmarks/outcome-write-t4.md) produces 11/20 successful actions for both learned gates, compared with 13/20 for retrieval. Each learned policy saves 72.8% of prompt tokens and about 36% of request time. Neither qualifies on answer quality.

The useful records missed by both gates are exactly the four current verification commands. Both gates also skipped that record on both validation repositories. The oracle writes the four verified commands and answers all four correctly, which closes the exact-value gap found in the earlier generated-adapter prototype. It still misnames one implementation path. These results identify separate selection and copying failure modes.

## Fresh holdout

The second run adds equivalent wording to the training records, retaining their executable success labels. It calibrates each gate's write threshold on the two validation repositories, with a failed write costing twice a useful write. The final four repos have new literal paths and commands and use different notes. Their outcomes do not enter gate training or threshold selection.

The follow-up serves each repo's adapter by temporarily merging its weights instead of using a per-token forward hook. It randomizes the order of arms within each repo, times the merge separately, and restores the exact frozen parameters. This tests a serving configuration that can amortize setup across repeated coding requests.

In the [fresh holdout](../benchmarks/outcome-write-fresh-t4.md), both learned gates select all 16 useful records and zero failed or irrelevant records. They choose identical write sets and produce identical action outcomes. Each scores **14/20** versus retrieval's **13/20**, including **10/12** executable checks versus **9/12**. The adapters improve implementation routing from one to three successes and preserve all four verification successes. They lose one report-placement case, and every arm misses the unsupported-filter decisions.

The learned method uses **1,760** prompt tokens versus **6,398** for retrieval. The BCE arm records **10.112 seconds** of CUDA generation and **10.154 seconds** of request time, versus **12.574** and **12.622 seconds** for retrieval. Both learned arms pass the predeclared serving gate on these fixtures. Label creation, gate training, literal writes, and merging cost **28.51 seconds** for BCE. At this measured mix, its projected break-even is **232** requests across the same four repositories. The setup cost outweighs serving savings in the 20-request pilot. Since the gates selected identical weights, their timing differences give no evidence of a benefit from InfoNCE.

```sh
python -m personalization.outcome_study --config configs/outcome-write-fresh.json --output-dir runs/outcome-write-fresh-t4
python -m personalization.outcome_results runs/outcome-write-fresh-t4/result.json runs/outcome-write-fresh-t4/report.md
```
