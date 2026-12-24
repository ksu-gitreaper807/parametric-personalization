# Parametric personalization on synthetic interaction histories

## Research question

Can adapting a language model's parameters preserve user-specific preferences after historical interactions are removed from the model's prompt? This pilot compares the same frozen, pinned Qwen2.5-1.5B-Instruct checkpoint across four conditions and a wrong-user control. The source data contains six authored synthetic profiles, later validation scenarios, and held-out tasks in new domains. The [architecture](architecture.md) and [reproduction commands](../README.md) describe how each condition receives its historical information.

## Results

| Exact generated answers | Baseline | Retrieval | LoRA | Hybrid | Wrong-user LoRA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unseen-domain choices | 12/30 | 19/30 | 15/30 | 19/30 | 11/30 |
| Held-out systems project | 1/6 | 1/6 | 1/6 | 1/6 | 1/6 |
| Factual recall | 0/6 | 4/6 | 0/6 | 2/6 | 0/6 |
| Updated weekday | 0/6 | 6/6 | 0/6 | 6/6 | 0/6 |
| Abstention on uncertain travel preference | 0/6 | 6/6 | 0/6 | 6/6 | 0/6 |
| Unrelated arithmetic | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |

With identical no-history prompts, LoRA gains five unseen-domain cases and loses two against the frozen model. It gains four cases and loses zero against a wrong-user adapter. The constrained option readout gives 13/36 to baseline, correct-user LoRA, and wrong-user LoRA across all choice tasks. The free-generation gain is therefore sensitive to the scoring method. These paired outcomes are consistent with a small user-specific effect on generated choices in this setup.

Retrieval has the highest exact factual score under the specified JSON protocol and matches hybrid on every paired unseen-domain choice. Inspecting the raw answers shows that retrieval and hybrid both name the correct fact in all six cases. Two retrieval replies and four hybrid replies contain malformed JSON. Both retrieval conditions recognize the changed preference and abstain on the authored uncertain case. The current evidence favors external memory for those exact questions. All models solve the arithmetic control, which provides a narrow interference check.

For the featured profile that values mechanisms and benchmarking, all five arms choose the CPU cache simulator. The reference prefers the GPU matrix multiplication project because it combines scratch implementation, hardware-level analysis, and controlled benchmarks. The simulator also fits much of the supplied evidence. Treat the example as a failed prediction against the predeclared synthetic rule. The [demo report](../benchmarks/phase5-demo.md) preserves each explanation.

## Compute and context

| Arm | Median prompt tokens | Share of 32,768-token window | Median request time | Total time for 60 requests |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 124 | 0.378% | 3.410 s | 222.55 s |
| Retrieval | 387.5 | 1.183% | 3.012 s | 191.23 s |
| LoRA | 124 | 0.378% | 3.569 s | 219.41 s |
| Hybrid | 387.5 | 1.183% | 3.365 s | 208.07 s |

With the same adapter active, dropping retrieval saves 15,437 input tokens across 60 requests, or 66.5%. The median matched request saves 263 tokens, freeing 0.80 percentage points of this model's context window. Baseline uses the same prompt budget as LoRA. The window headroom comes from removing retrieved records.

On the 36 choice tasks, removing retrieval saves a median 41.4 ms in the single scoring pass with LoRA active. Removing retrieval from the frozen model saves 48.6 ms in the same diagnostic. This measures a prompt-processing operation of fixed output length. Full requests include generated explanations and adapter activation. LoRA takes 14.7% more total measured request time than retrieval on the 60 paired tasks. The trace provides timing and CUDA allocation, with no measurements of energy or FLOPs.

All six LoRA runs preserve the frozen base hashes. The training loop takes 6.40 seconds per profile at the median and 41.07 seconds in total. Each saved adapter occupies 2,193,720 bytes. One user's compact JSON history has a median size of 14,942 bytes. Peak median generation allocation ranges from about 2.89 to 2.93 GiB. These measurements come from a single fixed-order run on a Colab T4 at FP16. Differences in output length and unmeasured run-to-run variation limit latency conclusions beyond this run.

## Overall answer quality

Retrieval gives 42/60 correct structured answers, hybrid 40/60, LoRA 22/60, and baseline 19/60. Each case has equal weight in these totals, so unseen-domain choices account for half the score. On matched cases, retrieval alone is correct and LoRA incorrect 20 times. The reverse occurs zero times. Retrieval and hybrid produce the same correct raw fact names. Their two-case strict gap comes from malformed hybrid JSON.

Retrieval and hybrid give the new Thursday planning preference with a dated supporting observation for user-02. LoRA answers Unknown. On that user's uncertain travel preference, LoRA expresses uncertainty but returns JSON null, while retrieval and hybrid provide the requested Unknown label. Both cases show why answer quality benefits from scoring the answer, evidence use, and output format separately. Explanation quality across the corpus still needs independent ratings.

The [paired compute and quality analysis](../benchmarks/compute-context-quality.md) includes P90 latency, per-user scores, matched wins and losses, constrained choices, and the raw-fact format check.

The [joint-target follow-up](joint-study.md) tested compact evidence with and without LoRA against full retrieval on fresh queries. Both policies cut prompt tokens by 46.4% but took more CUDA and full-request time, and recovered two fewer answers out of 36. Neither meets the combined target.

## Context-to-weight results

The generators trained on four profiles and produced LoRA weights in a forward pass for two held-out profiles. Mean-pool imitation and behavioral training each score 4/10 on unseen-domain choices, versus 6/10 for baseline and 5/10 each for retrieval, individually trained LoRA, and hybrid on the same subset. The behavioral generator abstains correctly on both uncertain-travel calls. It gives an unsupported project name on both factual questions. Both generators miss both planning-day and systems-project cases on the held-out profiles.

Imitation reduces its normalized effective-update residual to 0.037 on the four meta-training users. That fit coexists with weaker held-out choices than the reference conditions. Saved generated factors occupy 2,191,000 bytes per user. The median measured forward-pass time for the two generated adapters is about 28 ms for imitation and 27 ms for behavioral training, excluding context encoding. Those timings include the first user invocation and have two samples per method.

Attention-pooled imitation also scores 4/10 on the same unseen-domain choices. SFT plus pairwise preference loss scores 6/10 on those choices, compared with 5/10 from SFT-only LoRA and 6/10 from baseline. It misses both featured projects, both factual questions, both temporal questions, and both calibration cases. This small comparison gives a signal for evaluating the extra pairwise term on a larger user split.

## Temporal replay

The [four-date replay](../benchmarks/temporal/timeline.json) tracks a synthetic user's change from Monday to Thursday. Retrieval answers correctly at all four dates. The generated adapter predicts Monday throughout, scoring 2/4 before and after the change combined. Every gradient publication policy abstains on all four weekday queries, including policies that publish a fresh version as soon as the change is confirmed. All schedules miss the stable systems-project control, so this replay leaves behavioral forgetting unresolved.

Deleting the copied current-day record removes it from the external store and subsequent retrieval. The saved adapter's bytes and its no-history reply stay the same. This is an external-deletion control. A fuller unlearning study would need a model that demonstrably learned the fact and a comparison against retraining without the record.

## Limits and next experiments

The synthetic profiles express a small set of authored themes in recurring language. Multiple tasks from one profile are dependent, and repeated answers to the same prompt give limited population evidence. The observed difference could change with varied wording, larger numbers of users, alternative base models, adapter ranks, or richer retrieval. The abstention and interference probes each cover one narrow task type. A larger study should use independent real-user preference labels, broader unrelated benchmarks, multiple seeds, and explicit judgments of whether explanations cite supported observations.

The [full raw comparison](../benchmarks/sft-v1-test.json) contains 300 paired evaluation rows. The [benchmark tables](../benchmarks/sft-v1-test.md) report exact answers, parse rates, constrained choices, costs, and the paired preference contrasts.
