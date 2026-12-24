# Research conversation

User requests, research goals, assistant updates, and final answers from this project thread through the request to publish it. Dates are in UTC. Repository links replace local paths where possible.


## 01 · User goal · 2026-12-12 16:18 UTC

The initial parametric-personalization research goal was supplied in a local objective file.


## 02 · User goal · 2026-12-12 16:21 UTC

The initial parametric-personalization research goal was supplied in a local objective file.


## 03 · Assistant update · 2026-12-12 16:21 UTC

I’ll read the goal file and check for prior progress.


## 04 · Assistant update · 2026-12-12 16:22 UTC

I’m using the lean-build skill to scope the first experiment. The local NVIDIA driver has a version mismatch, so I’ve requested a Colab T4.


## 05 · Assistant update · 2026-12-12 16:23 UTC

Phase 1 will use a pinned Qwen2.5-1.5B checkpoint for frozen FP16 inference. I’ll measure generation latency and peak GPU memory before choosing whether to quantize the personalization runs.


## 06 · Assistant update · 2026-12-12 16:26 UTC

Frozen inference passed on the T4 at 2.89 GiB peak allocated. Phase 2 will use shared scenarios with chronological, domain-disjoint splits so user identity and test wording can’t leak through the prompts.


## 07 · Assistant update · 2026-12-12 16:27 UTC

The dataset passes split and leakage checks. Phase 3 will use lexical retrieval with explicit evidence status so we can inspect exactly what each prompt contains.


## 08 · Assistant update · 2026-12-12 16:29 UTC

The baseline and retrieval pilot is running. Phase 4 will train rank-4 LoRA adapters on historical decisions and verify the frozen weights with before-and-after hashes.


## 09 · Assistant update · 2026-12-12 16:30 UTC

The first adapter finished training. Phase 5 will reload adapters on a fresh base and compare all four arms, plus a wrong-user adapter control.


## 10 · Assistant update · 2026-12-12 16:33 UTC

The Colab adapter reload and switching tests passed. I’ll add a paired report that keeps accuracy, calibration, latency, and memory separate.


## 11 · Assistant update · 2026-12-12 16:33 UTC

All six adapters trained successfully, and the held-out demo is running. For Phase 7, I’ll encode stable, recent, episodic, and uncertain evidence separately and compare mean pooling with learned attention.


## 12 · Assistant update · 2026-12-12 16:35 UTC

All five demo arms chose the CPU cache simulator, while the synthetic rubric preferred the GPU project. Phase 8 will compare generated adapters trained to match LoRA updates with adapters trained directly on behavior.


## 13 · Assistant update · 2026-12-12 16:37 UTC

The larger comparison is running. Phase 9 will replay dated observations and compare adapter updates after every event, on a schedule, after confirmed drift, and by regenerating from context.


## 14 · User · 2026-12-12 16:38 UTC

stat


## 15 · Assistant update · 2026-12-12 16:38 UTC

The T4 smoke test passed, and all six adapters preserved the frozen base weights. All five demo arms missed the synthetic target. The 300-case comparison is running, and the generator and replay still need end-to-end runs.


## 16 · Assistant update · 2026-12-12 16:41 UTC

The follow-up runs are queued behind the comparison. They’ll test both generator objectives, attention pooling, preference training, and the temporal replay.


## 17 · Assistant update · 2026-12-12 16:47 UTC

I’m using the verify-and-stop skill to check the artifacts against the roadmap and confirm the reports match their underlying runs.


## 18 · Assistant update · 2026-12-12 16:49 UTC

The comparison reached 230 of 300 evaluations. The raw results will let me verify each matched prompt and report the outcomes separately by task.


## 19 · Assistant update · 2026-12-12 16:53 UTC

The 300-case audit passed. On unseen-domain choices, LoRA scored 15/30 versus 12/30 for baseline. Retrieval and hybrid each scored 19/30.


## 20 · Assistant update · 2026-12-12 16:54 UTC

The follow-up queue saw the finished process as still present. I’ve verified all 300 result rows and will relaunch only the waiting queue.


## 21 · Assistant update · 2026-12-12 16:59 UTC

Both generators scored 4/10 on unseen-domain choices. The behavior-trained generator abstained correctly on both uncertain cases. Attention, preference training, and replay are still running.


## 22 · Assistant update · 2026-12-12 17:05 UTC

Attention pooling also scored 4/10. The preference comparison finished, and the temporal replay is the last run underway.


## 23 · Assistant update · 2026-12-12 17:10 UTC

The replay finished. I’ll export the saved versions and check the final report against the raw results.


## 24 · Assistant · 2026-12-12 17:13 UTC

Built and verified the [personalization research framework](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/README.md#L1) on a Colab T4. It includes three runnable notebooks, saved adapters, and reproducible benchmarks.

- On 30 unseen-domain choices, baseline scored **12**, LoRA without history scored **15**, and retrieval and hybrid each scored **19**. LoRA’s gain disappeared under constrained scoring.
- Both generated-adapter approaches scored **4/10** versus **6/10** for baseline on the same held-out users. Retrieval was the only approach that followed the preference change throughout the temporal replay.

The [research report](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/docs/research-report.md#L1) explains the results and their limits. All 14 tests passed on Colab. The work took about 52 minutes, and the runtime was released.


## 25 · User · 2026-12-12 17:15 UTC

explain the work done


## 26 · Assistant · 2026-12-12 17:15 UTC

I built and ran a research framework to test whether a language model can learn someone’s preferences in its weights and use them later without seeing their conversation history.

**How the experiment worked**

I created six synthetic users with different priorities, facts, and preferences that change over time. Earlier interactions supplied the training history. Later tasks used new domains and measured preference prediction, factual recall, adaptation to change, and whether the model admitted uncertainty.

On a Colab T4, I ran the same frozen Qwen2.5-1.5B model under five conditions:

| Condition | What the model received |
| --- | --- |
| Baseline | The question alone |
| Retrieval | The question and relevant records from the user’s history |
| LoRA | The question and a small set of extra weights trained for that user |
| Hybrid | Both the retrieved records and the user’s LoRA weights |
| Wrong-user control | An adapter trained for a different user, to test whether any gain depended on whose adapter was loaded |

I saved each adapter separately and verified that training left the base weights unchanged. I also built a generator that turns a structured history into LoRA weights in one forward pass. One version learned to imitate individually trained adapters. The other learned directly from how its generated adapters affected answers.

**What the results showed**

- **LoRA showed a modest, scoring-sensitive effect.** On 30 unseen-domain choices, it scored **15/30** versus **12/30** for baseline and **11/30** with the wrong user’s adapter. Baseline and LoRA tied when scoring forced a choice among the listed options.
- **Retrieval was strongest overall in this pilot.** Retrieval and hybrid both scored **19/30** on unseen-domain choices. Retrieval also followed the change from Monday to Thursday throughout the temporal replay. The generated adapter kept answering Monday.
- **Generated adapters worked technically, with weaker held-out performance.** Both generator versions scored **4/10** on unseen-domain choices for the two held-out users, versus **6/10** for baseline on those same cases.

The study shows how to measure personalization separately from factual recall and preference changes. Its evidence is limited to six authored profiles and one base model. The [research report](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/docs/research-report.md#L1) explains the findings, and the [project README](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/README.md#L1) links to the Colab notebooks and reproduction commands.


## 27 · User · 2026-12-12 17:17 UTC

I want a more dense study, include the compute save, the context window save, the better overall answers


## 28 · Assistant update · 2026-12-12 17:18 UTC

I’ll expand the study with measured compute and context costs, plus a paired comparison of answer quality.


## 29 · Assistant update · 2026-12-12 17:18 UTC

LoRA cut prompt size, but retrieval finished requests faster. I’ll separate those findings and check what drove the quality gap.


## 30 · Assistant · 2026-12-12 17:20 UTC

I expanded the [research report](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/docs/research-report.md#L24) and added a [paired compute and answer-quality analysis](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/benchmarks/compute-context-quality.md#L1) covering all 300 responses.

| Method | Median prompt | Median request time | Correct structured answers |
|---|---:|---:|---:|
| Baseline | 124 tokens | 3.410 s | 19/60 |
| Retrieval | 387.5 tokens | **3.012 s** | **42/60** |
| LoRA | 124 tokens | 3.569 s | 22/60 |
| Hybrid | 387.5 tokens | 3.365 s | 40/60 |

- **Context savings.** Holding the adapter fixed, removing retrieval saved **66.5% of input tokens** across the workload. The median matched request freed **263 tokens**, or **0.80 percentage points** of the 32K window.
- **Compute savings.** The shorter prompt saved **41.4 ms** at the median on a single scoring pass with LoRA active. For full answers, LoRA took **14.7% more measured request time** than retrieval across the 60 cases, before training costs.
- **Better answers.** Retrieval alone succeeded on **20 cases that LoRA missed**, with zero cases going the other way. Retrieval and hybrid both named all six facts correctly in their raw responses. Hybrid’s two extra strict failures came from malformed JSON.

On this synthetic workload, **retrieval gave the best combination of answer correctness and measured latency**. LoRA’s clearest benefit was freeing context space and reducing single-pass prompt processing time.


## 31 · User · 2026-12-12 17:26 UTC

how did removing retrivial save context window? I thought the model weights were being updated directly


## 32 · Assistant · 2026-12-12 17:26 UTC

Yes, the experiment trained weights. The key distinction is **where the personalization enters the model at inference time**.

- **LoRA only:** The model receives the question. The trained adapter changes how some layers process it. The adapter’s weights take up model memory, but they occupy zero positions in the prompt.
- **Hybrid:** The model uses **the same trained adapter** and also receives retrieved history written into the prompt. Those records use context tokens just like any other input text.

So removing retrieval meant keeping the weight update and dropping the extra text. The median prompt went from **387.5 tokens to 124 tokens**. The maximum context window stayed at **32,768 tokens**. More of it was available for the rest of the conversation or the reply.

In this experiment, LoRA trained small additive updates while keeping the original model weights frozen. Directly fine-tuning the original weights would have the same context-budget property. The trade-off is that a weight update might learn a recurring preference without reliably remembering a specific fact, such as which day the user currently prefers. Retrieval can put that exact fact in front of the model.


## 33 · User · 2026-12-12 18:14 UTC

the entire goal is to save compute, the context windows, the better overall answers


## 34 · Assistant update · 2026-12-12 18:14 UTC

I’ll treat all three as one pass criterion and check what we can test against retrieval.


## 35 · Assistant update · 2026-12-12 18:14 UTC

The pilot missed the joint goal. I’ll test whether shorter evidence can preserve answer quality and reduce request time.


## 36 · Assistant update · 2026-12-12 18:19 UTC

The follow-up is running on 36 matched questions. It checks whether answers improve beyond cleaner JSON.


## 37 · Assistant update · 2026-12-12 18:22 UTC

Half the evaluations are complete. Lower token counts alone won’t pass the gate.


## 38 · Assistant update · 2026-12-12 18:25 UTC

The shorter prompt triggered verbose prose and broke answer parsing. I’ll keep the original response instructions and retest the shorter evidence.


## 39 · Assistant update · 2026-12-12 18:31 UTC

The shared-format retest is on its final profile.


## 40 · Assistant · 2026-12-12 18:33 UTC

The same system has to save compute, use less context, **and** give better answers. I tested that directly on 36 matched questions on a Colab T4.

| Method | Total prompt tokens | GPU generation time | Correct answers |
|---|---:|---:|---:|
| Full retrieval | 15,136 | 99.1 s | 34/36 |
| Compact retrieval | 8,110 | 108.2 s | 32/36 |
| Compact retrieval + LoRA | 8,110 | 111.8 s | 32/36 |

**Neither compact method met the goal.** Both cut prompt tokens by **46.4%**, but both took more GPU time and missed the same two preference questions. Adding LoRA preserved the context savings and recovered neither answer.

Full retrieval remains the best measured system on this workload. The [follow-up report](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/benchmarks/compact-november.md#L1) records all three criteria so a context saving alone can’t count as success.


## 41 · User · 2026-12-12 18:38 UTC

on that point, the model must learn what to learn as a learnt weight and not


## 42 · Assistant · 2026-12-12 18:38 UTC

Yes. The decision about **what to learn** should itself be learned. The model would see a stream of interactions and learn when an observation is worth encoding in its weights, how strongly to update, and when to skip it. Later, unseen questions would test whether those updates improved answers enough to justify their compute cost.

Our LoRA runs never tested that decision. They trained on examples we selected, so they tested whether weights could carry personalization, while leaving the choice of what to learn to us.

Your sentence ends at “and not.” Did you mean the model should learn **what to leave out of its weights**, or that it should also answer **without retrieval at inference time**? Both can be requirements.


## 43 · User · 2026-12-12 18:40 UTC

can you develop such an adaptor for teaching the model what to make into a learnt wieght and not a learnt wieght, what do you think of using contrastive learning for this as well using infonce


## 44 · Assistant update · 2026-12-12 18:41 UTC

I’ll build a learned write gate and test InfoNCE as an auxiliary to downstream answer quality.


## 45 · Assistant update · 2026-12-12 18:42 UTC

I’ll give the gate a hard write budget. Future no-history answers will train it, and an ablation will test InfoNCE’s contribution.


## 46 · User · 2026-12-12 18:42 UTC

over here I think we need to pick a domain to work under, let the domain be coding, and agentic AI work


## 47 · User · 2026-12-12 18:43 UTC

for contrastive learning specifically


## 48 · Assistant update · 2026-12-12 18:43 UTC

I’ll use coding-agent decisions as the contrastive pairs: correct repo actions against stale commands, wrong locations, and unsupported guesses.


## 49 · Assistant update · 2026-12-12 18:48 UTC

Training is complete. I’m comparing the two gates on repositories they haven’t seen.


## 50 · Assistant update · 2026-12-12 18:57 UTC

The benchmark finished. I’ll verify the written records and save the policy checkpoints.


## 51 · Assistant update · 2026-12-12 18:58 UTC

InfoNCE changed which records were written, but it didn’t improve the held-out coding-agent answers.


## 52 · Assistant · 2026-12-12 19:00 UTC

I built a [selective LoRA adapter for coding agents](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/docs/selective-agent-weights.md#L1). It learns which repository observations to write into weights, can skip every record, and answers using the resulting adapter and the current question.

**InfoNCE is useful as an auxiliary signal.** For a verification task, the positive is the current command, such as `make check`. The negatives are plausible mistakes, such as a stale `make smoke` command or a temporary workaround. The main training signal is whether the generated weights help the model give the correct answer later. [Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748)

**The [held-out pilot](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/benchmarks/agent-write-t4.md#L1) exposed the key gap.** The learned gate scored **4/10**, the InfoNCE variant **3/10**, and retrieval **7/10**. Both adapters cut median prompt length from **356.5 to 109 tokens** and ran faster, but neither improved overall answers. In one case, InfoNCE selected the record containing `make check`, yet the model still answered `tox -e unit`. Selecting the right record and encoding its exact value are separate problems.

For agentic coding, I’d use **verified tool outcomes** to build stronger contrastive pairs: replay a task with and without a candidate memory and measure whether the command or patch succeeds. That gives the gate a signal about what was actually worth learning.


## 53 · User goal · 2026-12-12 19:04 UTC

continue tests and training


## 54 · Assistant update · 2026-12-12 19:05 UTC

I’ll check the saved runs, then continue training against executable coding-task outcomes.


## 55 · Assistant update · 2026-12-12 19:06 UTC

The prior run selected the right record but lost its exact value. I’ll test outcome-trained selection with direct LoRA writes.


## 56 · Assistant update · 2026-12-12 19:09 UTC

The fixture accepts the current check and rejects the stale suite. I’ll start the training and held-out run.


## 57 · Assistant update · 2026-12-12 19:12 UTC

The validation gate skipped both reworded check commands. I’ll train on paraphrased records and use a fresh holdout.


## 58 · Assistant update · 2026-12-12 21:18 UTC

The oracle wrote all four verification commands correctly. Both learned gates skipped those records, so the next run calibrates selection on validation.


## 59 · Assistant update · 2026-12-12 21:20 UTC

Both calibrated gates retained all four useful records on validation. The fresh holdout run is halfway through.


## 60 · Assistant update · 2026-12-12 21:22 UTC

The fresh holdout passed all three serving gates. I’ll verify the checkpoints and account for training costs.


## 61 · Assistant · 2026-12-12 21:24 UTC

Continued training and testing. The [fresh coding-agent holdout](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/benchmarks/outcome-write-fresh-t4.md#L1) passed all three **serving** criteria against retrieval:

| Metric | Retrieval | Learned LoRA |
|---|---:|---:|
| Successful actions | 13/20 | **14/20** |
| Input tokens | 6,398 | **1,760** |
| GPU generation time | 12.57 s | **10.11 s** |

Training the gate on executed outcomes and paraphrased notes let it retain all 16 useful records and skip every distractor. InfoNCE selected the same records and produced the same answers as the simpler gate.

The gain is small and limited to synthetic repositories. Offline setup cost **28.5 seconds**, with a projected break-even of **232 comparable requests**. All 39 tests passed, and the checkpoints were saved. The goal run took about 2 hours 20 minutes.


## 62 · User goal · 2026-12-13 05:19 UTC

I want you to self iterate and discover an actual speedup and better ultimate answers via LoRA/hybrid, try to tackle making the same application against LoRA/Hybrid and baseline, study it's benchmark, see how the inclusion of personalized weights affects the model's F1 score/confusion matrix, make it sweep, and the adaptor based on how many times a particular concept or word is taked about, increases the weighted bias towards that concept, ultimately it is to study if there is going to be an actual speed up in inference, more saved on the context window, and overall having better results


## 63 · Assistant update · 2026-12-13 05:20 UTC

I’ll benchmark the same coding-agent app across frozen, retrieval, LoRA, and hybrid modes, then sweep how repeated mentions change the adapter.


## 64 · Assistant update · 2026-12-13 05:21 UTC

The goal is paused. I’ll release the Colab runtime if the allocation went through.


## 65 · Assistant · 2026-12-13 05:21 UTC

Goal paused before any code changes, training, or benchmark runs. The Colab runtime was released.


## 66 · Assistant update · 2026-12-13 05:22 UTC

I’ll resume with a shared action selector and a held-out frequency sweep.


## 67 · Assistant update · 2026-12-13 05:24 UTC

Every arm will use the same action menu and one-pass decoder, so decoding changes can’t inflate the adapter’s speedup.


## 68 · Assistant update · 2026-12-13 05:30 UTC

Development favored typed LoRA. I’ll test a hybrid that retrieves only when the requested concept has no saved weights.


## 69 · Assistant update · 2026-12-13 05:33 UTC

The first hybrid beat full retrieval on speed, context, and F1. Frequency scaling helped less than flat weights, so I’ll test milder scaling.


## 70 · Assistant update · 2026-12-13 05:39 UTC

The fallback hybrid beat both retrieval baselines on the fresh holdout. I’ll now check whether dose-aware training improves the frequency effect.


## 71 · Assistant update · 2026-12-13 05:43 UTC

Fallback verified 88 of 90 actions and roughly halved full-retrieval latency. The dose-aware run is still underway.


## 72 · Assistant update · 2026-12-13 05:49 UTC

Dose-aware training improved the correct-action margin in 22 of 24 probes. I’ll verify the saved adapters reproduce the result.


## 73 · Assistant update · 2026-12-13 05:51 UTC

The saved adapters reproduced all 105 decisions on the replay fixture. I’m saving the trained components locally.


## 74 · Assistant · 2026-12-13 05:54 UTC

The **frequency-weighted hybrid passed all three serving gates** on 90 matched actions across six held-out coding fixtures. Every arm used the same application and decoder. [Benchmark and confusion matrices](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/benchmarks/frequency-dose-t4.md#L1)

| Method | Macro F1 | Verified actions | Prompt tokens | Request time |
|---|---:|---:|---:|---:|
| Frozen baseline | 0.583 | 45/90 | 8,976 | 3.571 s |
| Full retrieval | 0.965 | 85/90 | 29,946 | 6.749 s |
| Compact retrieval | 0.789 | 67/90 | 13,268 | 3.903 s |
| LoRA | 0.957 | 82/90 | 8,976 | 3.218 s |
| **Hybrid** | **0.990** | **88/90** | **9,768** | **3.523 s** |

The hybrid used **67% fewer prompt tokens** and **48% less request time** than full retrieval. It used the learned weights for familiar concepts and retrieved evidence only when the requested concept lacked an adapter.

**Frequency changed the model’s scores.** Raising a concept from one to eight confirmed mentions improved the correct action’s logit margin in **22 of 24** controlled probes. Weighted and flat hybrids chose the same 90 actions, so the frequency ramp improved margins without a measured accuracy gain over flat weights.

Setup took about **250 seconds**, with a projected break-even near **7,000 requests** against full retrieval. All 46 tests passed, and reloaded weights reproduced all 105 decisions on the replay fixture. The goal run took about 33 minutes.


## 75 · User goal · 2026-12-13 06:16 UTC

continue testing with bigger holdouts and a big application, each of the models get the same amount of information and hence same prompts to develop the application


## 76 · User · 2026-12-13 06:21 UTC

also i want another set where the weights are updated everytime the context window is filled


## 77 · Assistant update · 2026-12-13 06:22 UTC

I’ll build a larger coding benchmark with identical prompts across arms, including one that updates its weights when the context window fills.


## 78 · Assistant update · 2026-12-13 06:23 UTC

The benchmark will score actual Python patches and the assembled application. The rollover arm will train after each full native-token window.


## 79 · Assistant update · 2026-12-13 06:31 UTC

The GPU run has started. I’m checking that the hidden tests pass with a reference implementation so the scoring can distinguish model failures from test errors.


## 80 · Assistant update · 2026-12-13 06:33 UTC

The reference release passed all 192 hidden feature checks and all 12 integration scenarios. I’ll report generation time separately from the cost of filling the context and updating the weights.


## 81 · Assistant update · 2026-12-13 06:38 UTC

The first milestone is complete. All three arms used 28,401 prompt tokens. The frozen model passed 28 of 66 hidden checks, fixed LoRA passed 40, and full-window LoRA passed 37. Two milestones and the assembled application checks are still running.


## 82 · Assistant update · 2026-12-13 06:42 UTC

The rolling adapter has completed its third update, and 55 of the 96 code responses are in. The run is still generating patches for the second milestone.


## 83 · Assistant update · 2026-12-13 06:44 UTC

Two milestones are complete. Fixed LoRA leads with 77 of 132 hidden checks. Frozen and full-window LoRA are tied at 64. The final 30 code responses and the integration checks are still running.


## 84 · Assistant update · 2026-12-13 06:48 UTC

The fourth update is saved. The frozen and fixed arms have finished generating all 32 patches. The rolling arm is finishing its last patches before the three releases go through integration checks.


## 85 · Assistant update · 2026-12-13 07:14 UTC

The final scores are in. Full-window LoRA passed 86 of 192 hidden checks, versus 91 for fixed LoRA and 78 for frozen. All three releases passed 1 of 12 integration scenarios. The scoring replay matched the recorded results. I’m exporting the checkpoints and generated patches.


## 86 · Assistant update · 2026-12-13 07:16 UTC

The integration failures had a shared cause. Every arm used `math.ceil` in a shipping function whose supplied environment did not include `math`. Replacing just that function in a diagnostic run raised frozen and fixed LoRA to 3 of 12 scenarios each. The rolling release still passed 1 of 12 because its stock calculation rejected an in-stock order.


## 87 · Assistant · 2026-12-13 07:17 UTC

I ran the full-window update arm on HarborOps, a Python and SQLite dispatch application with 32 coding tasks. It updated its LoRA weights after each of four **32,768-token context fills**, carrying the learned weights forward and training on six slices from each filled window. All three arms received identical archive tokens and coding prompts.

| Arm | Weight updates | Hidden checks passed | Integration scenarios passed | Measured compute time |
|---|---:|---:|---:|---:|
| Frozen | 0 | 78/192 | 1/12 | 329.1 s |
| Fixed LoRA | 1 | **91/192** | 1/12 | 339.0 s |
| Full-window LoRA | 4 | 86/192 | 1/12 | 355.7 s |

Fixed LoRA produced the most correct code in this run. Full-window LoRA passed eight more checks than frozen, but five fewer than fixed LoRA while taking **4.9% more measured compute time**. Each arm used **82,652 coding input tokens**, so the matched-prompt comparison measured **zero input-token savings**. All three releases hit the same shipping-function failure during order launch.

I verified all four checkpoints and replayed the application checks. The study took about 49 minutes. [Full report](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/benchmarks/harbor-holdout-t4.md) · [Raw results](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/benchmarks/harbor-holdout-t4.json) · [Final rolling checkpoint](https://github.com/ksu-gitreaper807/parametric-personalization/releases/download/research-archive-v1/harbor-holdout-t4.tar.gz)


## 88 · User · 2026-12-13 07:49 UTC

why is the compute time increasing? what is the overhead introduced by the adapter


## 89 · Assistant update · 2026-12-13 07:54 UTC

I’ll break down the timing difference between fixed and full-window LoRA and check which adapter costs the benchmark timed.


## 90 · Assistant · 2026-12-13 07:54 UTC

The full-window arm took **16.69 seconds more** than fixed LoRA. Only **2.45 seconds** of that difference came from the extra weight updates. Most of the increase showed up during generation.

| Measured phase | Fixed LoRA | Full-window LoRA | Difference |
|---|---:|---:|---:|
| Code generation | 268.99 s | 284.22 s | **+15.23 s** |
| Adapter training | 1.20 s | 3.66 s | **+2.45 s** |
| Archive prefill | 68.77 s | 67.78 s | −0.99 s |

**Identical prompts produced different-length answers.** Full-window LoRA generated 173 extra tokens. At the fixed arm’s average rate, those tokens account for roughly **6.7 seconds** of the generation gap. On the 13 tasks where both arms generated exactly the same number of tokens, full-window LoRA took **113.80 seconds** versus **114.64 seconds** for fixed LoRA. This single run leaves the rest of the generation gap unexplained. [Raw timings](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/benchmarks/harbor-holdout-t4.json)

**The adapter’s direct costs are training and merging.** The benchmark folded the LoRA update into the model’s weight matrices before generation, so each token used the same matrix shapes with no separate adapter pass. The merge itself was outside the timed phases. Both LoRA arms also peaked at about **149 MiB more allocated GPU memory** than frozen inference. [Merge implementation](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/personalization/literal_writer.py#L31)


## 91 · User · 2026-12-13 07:55 UTC

also what is Integration scenarios passed?


## 92 · Assistant · 2026-12-13 07:55 UTC

**Integration scenarios passed** counts how many of 12 end-to-end workflows worked when each model’s generated patches were assembled into the HarborOps application. For example, the suite checks whether submitting the same order twice reserves stock only once, and whether an order survives a database restart. The 192 unit checks test individual functions in isolation.

All three arms passed **1 of 12** integration scenarios. They correctly rejected an order with insufficient stock and left inventory intact. A shared shipping-calculation failure blocked order creation, so it also caused several downstream scenarios to fail. [Full benchmark report](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/benchmarks/harbor-holdout-t4.md)


## 93 · User · 2026-12-13 07:56 UTC

what is your current stage inference


## 94 · Assistant · 2026-12-13 07:56 UTC

My current conclusion is that **fixed LoRA is the stronger baseline for application development**. It passed 91 of 192 hidden checks versus 86 for full-window LoRA, and the rolling arm took 4.9% more measured compute time. All three releases passed only 1 of 12 integration scenarios, so the experiment has yet to demonstrate a reliable application build.

At inference time, the learned LoRA weights are merged into the model before it generates code. The full-window arm trains between windows. All arms received the same prompts, so this run measured **zero context savings**.

The open question is whether **selectively writing durable coding knowledge into weights** lets us shorten later prompts while preserving or improving application correctness. The earlier selective-retrieval results were promising on narrower coding decisions. HarborOps has yet to show that benefit on an assembled application.


## 95 · User goal · 2026-12-13 07:57 UTC

selectively writing durable coding knowledge into weights lets us shorten later prompts while preserving or improving application correctness. The earlier selective-retrieval results were promising on narrower coding decisions. HarborOps has yet to show that benefit on an assembled application. continue tests and expriments for this question


## 96 · Assistant update · 2026-12-13 07:57 UTC

I’ll use the lean-build skill to extend HarborOps with a matched short-prompt comparison and test whether selective weight writes improve the assembled application.


## 97 · Assistant update · 2026-12-13 08:00 UTC

The comparison now has three arms. Retrieval will get the approved maintenance record in its prompt. The frozen and selective-LoRA arms will get the same shorter prompt. All three will have the same repair opportunity against public checks before their releases face the hidden tests.


## 98 · Assistant update · 2026-12-13 08:06 UTC

In the first 11 features, selective LoRA passed 56 of 66 hidden checks, compared with 45 for frozen short. Both started with identical prompts. The selective arm needed three repairs versus six for frozen short. Retrieval and the assembled-release checks are still running.


## 99 · Assistant update · 2026-12-13 08:09 UTC

After 22 features, selective LoRA leads on hidden checks with 108 of 132. Retrieval passed 99 and frozen short passed 89. Including repairs, selective LoRA used 7,224 input tokens versus retrieval’s 11,345. I’ve also queued a policy-swap test to check whether generated code follows the rules stored in each adapter.


## 100 · Assistant update · 2026-12-13 08:13 UTC

The 32-feature run confirmed the savings. Selective LoRA used 25.4% fewer input tokens and 26.5% less serving time than retrieval, and it passed 150 hidden checks versus 147. The assembled result is still weak. Selective LoRA passed only 1 of 12 original scenarios, and every arm failed all 20 order lifecycles. I’m testing a stronger public repair loop before treating this as an assembly-level result.


## 101 · Assistant update · 2026-12-13 08:17 UTC

The policy swap showed that the weights carried two exact rules. Both correctly paired adapters generated the right reference separator and express-distance threshold. They missed the billing increment and route-preparation allowance. The full-application repair run is now testing whether stronger public checks can catch those kinds of coding errors before release.


## 102 · Assistant update · 2026-12-13 08:23 UTC

The 3B model repeatedly makes some of the same arithmetic and edge-case errors even with public examples. I’ve started the same three-arm comparison on a 7B coding model to test whether a stronger base can produce a working release while preserving the shorter prompts.


## 103 · Assistant update · 2026-12-13 08:28 UTC

The 7B selective arm passed 64 of 66 hidden checks in the first milestone, versus 50 for frozen short. It used 2,629 input tokens including repairs, versus 3,539 for frozen short. Retrieval and the full release tests are still pending.


## 104 · Assistant update · 2026-12-13 08:30 UTC

The 7B selective release now passes order launch, duplicate-order handling, stock shortage, conflicting references, and route planning. At the same point, retrieval passes only the stock-shortage scenario. Selective LoRA also leads 127 to 98 on hidden feature checks and has used about half the input tokens. The final modules and lifecycle tests are still running.


## 105 · Assistant update · 2026-12-13 08:34 UTC

The 7B selective release passed 180 of 192 hidden feature checks and 10 of 12 original integration scenarios. Retrieval passed 148 and 1, respectively. I’m now replaying both releases on the fresh lifecycle cases and auditing the token and timing totals.


## 106 · Assistant update · 2026-12-13 08:37 UTC

The 7B replay confirmed 40.4% fewer input tokens, 23.4% lower serving time, and five of six fresh scenarios passed. All 50 full order lifecycles still failed. The selective release’s ledger code was a blocker, so I’m running the same public contract repair process across all three 7B releases and will score them on the held-out lifecycles again.


## 107 · Assistant · 2026-12-13 08:41 UTC

Selective weight writes improved the assembled HarborOps application on the 7B coding model. After the same public repair process, the adapter used **53.1% fewer input tokens** and **40.6% less serving time** than targeted retrieval, while passing more feature checks and application scenarios.

| Arm | Input tokens | Serving time | Hidden checks | Integration scenarios |
|---|---:|---:|---:|---:|
| Retrieval | 27,200 | 242.47 s | 172/192 | 2/12 |
| Frozen short | 16,340 | 187.76 s | 175/192 | 2/12 |
| Selective LoRA | **12,770** | **143.95 s** | **182/192** | **10/12** |

Including the **40.75 seconds** spent selecting records and training the adapter, selective LoRA still took **23.8% less measured time** than retrieval. It also passed **5 of 6** fresh application scenarios versus **3 of 6** for retrieval.

The result has a clear limit. **Every arm failed all 30 full order lifecycles.** In the selective release, ledger code still mishandled duplicate events and daily balances. Both BCE and InfoNCE selected the same eight durable records, so the incremental benefit of InfoNCE remains open.

The study took about 43 minutes. [Full report](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/benchmarks/harbor-selective-l4.md) · [Verified 7B adapter](https://github.com/ksu-gitreaper807/parametric-personalization/releases/download/research-archive-v1/harbor-selective-l4.tar.gz)


## 108 · User · 2026-12-13 08:49 UTC

explain me the mechanism of the adapter


## 109 · Assistant · 2026-12-13 08:49 UTC

The HarborOps adapter has two parts. **A write gate decides which past records are worth learning. LoRA turns the selected records into changes to the coding model’s weights.**

1. **Decide what to learn.** Each of the eight modules had three maintenance records, including a long-lived practice, a temporary preview, and a legacy rule. The gate scored them using usage across releases, validation results, and rollback history. InfoNCE trained the gate to rank records that survived into later releases above competing records from the same module. The gate kept at most one record per module. In this run it selected eight. BCE alone selected the same eight, so both objectives led to the same write set. [Write gate](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/personalization/harbor_retention.py)

2. **Write the knowledge into weights.** The coding model practiced completing older coding tasks and summarizing the selected guidance. One quoting example showed how to round up with integer arithmetic. A later task asked the model to implement HarborOps weight bands, which uses the same principle. Training scored the model on the expected completion and updated only small rank-8 matrices attached to its attention query and value projections. The backbone stayed frozen. [Adapter training](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/personalization/harbor_selective.py)

3. **Use the learned weights at inference.** Before generating code, the runner folds each learned update into the corresponding weight matrix, \(W_{\text{serve}} = W + (\alpha/r)BA\). The model then runs its usual layers with those merged weights. Each coding prompt still supplies the feature contract and a public smoke check. The historical record and its examples can be left out because the training has already changed how the model responds to the task. [Weight merge](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/personalization/literal_writer.py#L31)

The **policy-swap experiment** shows what that means in practice. With identical short prompts, swapping the adapter changed which reference separator and express-distance threshold the generated code used. Billing and route-preparation rules transferred less reliably. The knowledge is encoded in the model’s behavior, so executable checks are what tell us whether it carried through to the application. [Policy-swap results](https://github.com/ksu-gitreaper807/parametric-personalization/blob/main/benchmarks/harbor-selective-t4.md)


## 110 · User · 2026-12-24 03:13 UTC

can you push all the outputs and works and the chat to a github page using entire-cli and gh
