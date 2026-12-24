# Frequency-weighted coding-agent inference

All arms serve the same typed coding request. The application presents a shuffled action menu, scores its letters with one forward pass, and checks the selected action in the same bounded fixture. The selector uses Qwen's [last-position logits option](https://huggingface.co/docs/transformers/model_doc/qwen2), covering prompt processing and one action decision. Arbitrary natural-language answers and multi-step autonomous patching are outside this benchmark.

The trained gate selects earlier claims. Each retained claim gets a separate low-rank component trained on shuffled action menus and distinct historical question wording. Confirmations from distinct episodes count only if their source is observed and they support the same active literal claim. Copies of an event, guesses, clearly outdated records, and unrelated words cannot increase that claim's multiplier. A typed tool concept defines the scope for grouping synonyms. A confirmation count of `n` gives an effective coefficient of `min(cap, strength * n ** beta)`. A flat control sets beta to zero. Component updates can be merged together, or just the requested tool concept's component can be merged. The typed concept is part of the application's public interface.

## Selection protocol

Three development repositories rank baseline and adapter configurations. The grid sweeps strength, count exponent, retrieval depth, and routing. Selection first looks for a three-way gain against both full and compact retrieval, then ranks by macro F1, verified actions, elapsed request time, and input tokens. Only development data chooses the deployed settings. Six separate repositories receive frozen, full retrieval, tuned compact retrieval, LoRA, hybrid, and matched flat control arms. Retrieval sees the same claims and mention counts with repeated evidence collapsed.

The joint gate requires higher macro F1 and more verified actions, lower GPU and full-request time, and fewer input tokens. It is evaluated against full and tuned compact retrieval separately. A frozen no-history reference has the same prompt budget as no-history LoRA. A confused or unsupported class remains visible in the matrix even when it never appears as a true label. Separate model materialization and training times prevent interpreting a serving gain as a total compute saving at small volumes.

The independent dose test changes only the count used to scale one fixed component for one fixed prompt. It measures the expected action's logit margin at each count. Increasing the parameter coefficient is guaranteed up to the cap. Whether output confidence or correctness benefits is an empirical question.

## Confirmation design

The development sweep first favored typed components at strength 0.65. The follow-up narrows the strength and routing choices using that development evidence. It adds a hybrid that retrieves evidence only for tool concepts that have no trained component. This rule reads the adapter registry and the requested concept. It gets neither the expected answer nor an additional model call. A separate set of six untouched fixture repositories tests the resulting development-selected policies.

The [fallback confirmation](../benchmarks/frequency-fallback-t4.md) selects the missing-component hybrid on development data and retrieves on only 18 of 90 confirmation requests. On those 90 requests its macro F1 is **0.990**, with **88/90** verified actions. Full retrieval scores **0.926** and **80/90**. Tuned compact retrieval scores **0.778** and **66/90**. The hybrid uses **9,772** prompt tokens and **3.428 s** of measured request time, compared with **29,966** and **6.847 s** for full retrieval and **13,267** and **3.972 s** for compact retrieval. It takes about **13.7%** less time and uses **26.3%** fewer tokens against compact retrieval.

The fallback hybrid wins 24 actions and loses two relative to compact retrieval. Compared with full retrieval it wins ten and loses two. Abstention F1 is 1.000, up from 0.667 under full retrieval. Its ownership and report F1 each drop from 1.000 to 0.971. The matched flat hybrid makes the same 90 choices, so these quality gains establish a benefit from selective retrieval plus learned components. They do not establish a benefit from frequency weighting. Against compact retrieval the setup-time break-even is approximately 21,000 requests on the observed six-project mix. This is a projection from measured serving deltas and one-time component training, not a timed 21,000-request load test.

## Dose-aware training

The first [held-out results](../benchmarks/frequency-sweep-t4.md) show that full retrieval takes more time and input than the hybrid, which also achieves a higher F1. Flat weights give higher F1 than the tested frequency ramps. A fixed-prompt test finds that raising the count lowers the correct action's margin for many components.

Over 90 matched actions, the frequency hybrid reaches 0.966 macro F1 versus 0.949 with full retrieval and verifies 85 rather than 82 actions. It uses 13,400 rather than 30,109 prompt tokens and takes 3.805 rather than 6.839 seconds of warmed request time. The flat hybrid reaches 0.990 macro F1. No-history LoRA passes all three gates against compact retrieval, with 0.892 versus 0.799 macro F1 and 2.980 versus 3.974 seconds. The same LoRA falls below full retrieval on answer quality. Raising the dose from one to eight confirmations improves the margin for 8/24 components. The median change is -1.047 logits.

The next training variant learns each component at pairs of lower and higher strengths, with an auxiliary penalty if the correct option's margin drops at the higher strength. It searches gentler frequency exponents and applies a tighter scale cap. All settings are selected on development data and assessed on a distinct six-repository holdout.

The [dose-aware results](../benchmarks/frequency-dose-t4.md) select a typed fallback hybrid at strength 0.4 and exponent 0.25. It reaches **0.990 macro F1** and verifies **88/90** actions. Full retrieval reaches **0.965** and **85/90**. Compact retrieval reaches **0.789** and **67/90**. The hybrid uses 9,768 prompt tokens and 3.523 s of warmed request time, versus 29,946 tokens and 6.749 s for full retrieval. Relative to compact retrieval, its input falls **26.4%** and its request time falls **9.7%**.

The controlled increase from one to eight confirmations raises the correct action's margin for **22/24** components, with a median increase of **6.219 logits**. Every verification and workflow component improves. The weighted and flat hybrids still choose the same 90 actions. The observed discrete gains come from learned components and selective retrieval. The dose-aware workload used 249.88 seconds of component training and merge time. Its measured serving delta projects a wall-time break-even near 7,000 requests against full retrieval, or 59,300 against compact retrieval, for the same mix and no rewrites.

## Reproduction

```sh
python -m personalization.frequency_study --output-dir runs/frequency-sweep-t4
python -m personalization.frequency_results runs/frequency-sweep-t4/result.json runs/frequency-sweep-t4/report.md \
  --matrices runs/frequency-sweep-t4/confusions.json
python -m personalization.frequency_study --config configs/frequency-fallback.json --output-dir runs/frequency-fallback-t4
python -m personalization.frequency_results runs/frequency-fallback-t4/result.json runs/frequency-fallback-t4/report.md \
  --matrices runs/frequency-fallback-t4/confusions.json
python -m personalization.frequency_study --config configs/frequency-dose.json --output-dir runs/frequency-dose-t4
python -m personalization.frequency_results runs/frequency-dose-t4/result.json runs/frequency-dose-t4/report.md \
  --matrices runs/frequency-dose-t4/confusions.json
```

The study uses the earlier outcome-gate checkpoint and threshold from `runs/outcome-write-fresh-t4`. The report reruns fixture checks, reconstructs prompts, and recomputes the development selection and all confusion matrices.

The saved dose-aware components can serve the benchmark application without retraining:

```sh
python -m personalization.frequency_replay --run runs/frequency-dose-t4 --repo coral \
  --output runs/frequency-dose-t4/replay-coral.json
```

The [saved-weight replay](../benchmarks/frequency-dose-replay-coral.json) reproduces every one of the 105 decisions on that fixture across seven arms.
