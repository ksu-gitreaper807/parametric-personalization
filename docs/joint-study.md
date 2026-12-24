# Joint personalization target

The same serving system must reduce computation and context use while improving answer quality. The first study does not meet that target. Its no-history LoRA saves context, but retrieval answers more correctly and completes the measured requests sooner.

## Prospective comparison

The October follow-up keeps the existing frozen checkpoint and histories. It poses three new choices and three rewritten fact, preference-change, and uncertainty questions per profile. The new choice scenarios come from new domains. The fact and preference labels are deliberately the same facts in the historical records. Those questions test access to known evidence under new wording.

- B uses the original full retrieval and response instructions.
- E uses a compact evidence bundle of at most three verbatim excerpts and concise JSON instructions. Choice tasks prioritize the original directly observed stable preferences. Other tasks retrieve by text relevance. Status and date remain visible for recent and uncertain evidence.
- F uses the same compact prompt as E with the original per-user LoRA active. E and F separate the effect of adding the adapter from the effect of changing the serving prompt. B and E compare whole serving policies, including the changed instructions.

All three arms use the same greedy decoding budget. Requests are interleaved in seeded order for each question. The comparison checks total input tokens, elapsed CUDA generation intervals, elapsed request time, and correctness. The CUDA interval times the generation call on the GPU timeline. It includes gaps between kernels and gives no direct FLOP or power measurement. Adapter load and prior training-loop costs are recorded separately.

## Response-format check

The [October pilot](../benchmarks/compact-october.md) cut prompt tokens from 14,967 to 8,254. Both compact policies then generated longer replies, took more time, and produced nearly no usable JSON. The raw replies often lead with prose observations and reasoning. Some contain a plausible choice, fact, or abstention in the prose, so the failed structured readout cannot rank their full semantic quality.

The November follow-up uses fresh choice domains and rephrases the three evidence questions. All arms now share the original response instructions and prompt structure. E and F still use the same three-excerpt evidence bundle. This comparison changes the evidence presented to the model and, for F, the active adapter.

## Decision rule

A policy passes this pilot only if it reduces aggregate prompt tokens, CUDA generation time, and request time, while increasing both strict correct replies and recovered answers against B. Strict correctness requires valid JSON and the requested fields. Recovery also checks the answer field in malformed JSON, recognizes an option letter prefixed by “Option,” and counts explicit equivalents such as null as abstentions when the expected answer is Unknown. Factual recall, current preferences, and uncertainty must each maintain their recovered-answer scores. A serving pass for F would still require reporting the workload needed to amortize adapter training and loading.

The gate is descriptive and uses 36 matched questions from six synthetic profiles. It does not establish an improvement on independent users or across devices.

## Measured outcome

Neither compact policy passed all three gates in the [November benchmark](../benchmarks/compact-november.md). Sharing the response instructions restored the strict score to 32/36 for both compact arms, matching full retrieval. Recovered answers show a difference beyond formatting. Full retrieval scores 34/36 and both compact arms score 32/36.

Both compact policies reduce prompt tokens by 46.4%, freeing a median 213.5 tokens per request or 0.652 percentage points of the model's context window. Compact retrieval takes 9.2% more CUDA generation time and produces 9.2% more output tokens than full retrieval. Compact hybrid produces 13.8% fewer output tokens, yet takes 12.8% more CUDA generation time in this run. Total measured request times are 100.20 seconds for full retrieval, 109.37 seconds for compact retrieval, and 111.93 seconds for compact hybrid. Including the recorded adapter setup and prior training loop adds 42.25 seconds to the hybrid comparison.

All three policies recover all 18 fact, temporal, and uncertainty answers. The two paired losses for both compact policies are choices. For the seed-vault task, the compact replies abstain because the user has never mentioned a seed vault. Full retrieval transfers the preference for proven components and reliable delivery to the new domain. For the seismology task, both compact replies cite the user's secondary preference for understanding mechanisms and overlook the primary preference for benchmarking. The replies show where the compressed evidence led to weaker choices. They do not isolate which individual omitted records caused the difference.

Getting all three gains will require a serving policy that preserves the evidence used for unfamiliar choices and controls generation cost. Keep end-to-end compute and answer correctness in the gate alongside prompt size.

## Reproduction

Use a CUDA runtime with the model dependencies installed and the six saved SFT adapters from the original run.

```sh
python -m personalization.compact_study --adapters runs/sft-v1 --output runs/compact-october.json
python -m personalization.joint_results runs/compact-october.json runs/compact-october.md
python -m personalization.compact_study --task-set november --response-format shared \
  --adapters runs/sft-v1 --output runs/compact-november.json
python -m personalization.joint_results runs/compact-november.json runs/compact-november.md
```
