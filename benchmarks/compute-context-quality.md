# Compute, context, and answer quality

Matched analysis of 60 user-task pairs across five arms on Tesla T4 with float16 weights. Each arm answers the same ten tasks for each of the six synthetic users.

## Context-window use

Window share describes the prompt before generation. Median free tokens describe space left after the prompt, before reserving generation tokens.

| Arm | Median input tokens | Prompt window share | Median free tokens | Total input tokens | Total output tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · Frozen baseline | 124.0 | 0.378% | 32,644.0 | 7,764 | 5,544 |
| B · Retrieval | 387.5 | 1.183% | 32,380.5 | 23,201 | 4,868 |
| C · Reloaded LoRA | 124.0 | 0.378% | 32,644.0 | 7,764 | 4,242 |
| D · LoRA + retrieval | 387.5 | 1.183% | 32,380.5 | 23,201 | 4,162 |
| W · Wrong-user LoRA | 124.0 | 0.378% | 32,644.0 | 7,764 | 4,242 |

Removing retrieval with the adapter held fixed saves 15,437 prompt tokens over 60 calls (66.5% of D's input tokens) and 263 tokens per matched request at the median. That frees 0.80 percentage points of the 32,768-token window. The baseline uses the same prompt budget as LoRA.

## Measured compute costs

Request time sums recorded prompt preparation, adapter activation, and inference (tokenization, generation, and decoding). Checkpoint startup, training, and evaluation-only scoring are separate. CUDA peak allocation includes resident weights.

| Arm | Median request (s) | P90 request (s) | Sum of requests (s) | Median peak allocated (GiB) | Median choice forward (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 3.410 | 5.896 | 222.55 | 2.894 | 41.8 |
| B | 3.012 | 4.542 | 191.23 | 2.918 | 90.9 |
| C | 3.569 | 4.759 | 219.41 | 2.902 | 57.0 |
| D | 3.365 | 4.378 | 208.07 | 2.930 | 97.9 |
| W | 3.491 | 4.785 | 217.30 | 2.907 | 55.2 |

| First arm vs second | Median request delta (s) | First arm faster | Median choice-forward delta (ms) | Choice pairs |
| --- | ---: | ---: | ---: | ---: |
| A vs B | +0.322 | 25/60 | -48.6 | 36 |
| C vs D | +0.218 | 25/60 | -41.4 | 36 |
| C vs B | +0.550 | 19/60 | -33.5 | 36 |
| D vs B | +0.249 | 23/60 | +7.0 | 36 |
| C vs A | -0.091 | 31/60 | +13.3 | 36 |

The choice forward runs the same scoring operation once per prompt, without autoregressive generation. Shorter prompts reduce its measured wall time with model weights held fixed. It includes input preparation and score readout. This gives a practical prompt-processing comparison. The trace contains no GPU energy, FLOP, or isolated prefill measurements.

The logged LoRA training loop costs 6.40 seconds per profile at the median and 41.07 seconds over six profiles. LoRA without retrieval took longer than retrieval alone over the recorded requests. There is therefore no observed latency break-even against retrieval in this run. The timings come from one fixed-order experiment and generation lengths vary by arm.

## Overall answer quality

The strict score requires the reference answer in parseable JSON. Complete correct replies also contain the requested reasoning, observations, and assumptions fields. The field check measures structure. Judging whether an explanation is accurate or better written requires a separate rubric and independent ratings.

| Arm | Strictly correct | Valid answer objects | Complete and correct | Constrained choices | Raw exact facts |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 19/60 | 54/60 | 19/60 | 13/36 | 0/6 |
| B | 42/60 | 58/60 | 42/60 | 20/36 | 6/6 |
| C | 22/60 | 54/60 | 22/60 | 13/36 | 0/6 |
| D | 40/60 | 56/60 | 40/60 | 21/36 | 6/6 |
| W | 18/60 | 54/60 | 18/60 | 13/36 | 0/6 |

Each strict score gives one point per case. There are 30 unseen-domain choices and six cases apiece for the featured project, factual recall, temporal adaptation, uncertainty, and arithmetic. Raw exact facts are a post hoc format diagnostic based on the first quoted answer field.

| First arm vs second | First only correct | Both agree on correctness | Second only correct |
| --- | ---: | ---: | ---: |
| B vs A | 24 | 35 | 1 |
| C vs A | 5 | 53 | 2 |
| C vs W | 4 | 56 | 0 |
| B vs C | 20 | 40 | 0 |
| B vs D | 2 | 58 | 0 |

| User | Baseline | Retrieval | LoRA | Hybrid | Wrong-user LoRA |
| --- | ---: | ---: | ---: | ---: | ---: |
| user-01 | 5 | 8 | 6 | 8 | 6 |
| user-02 | 5 | 7 | 4 | 7 | 3 |
| user-03 | 1 | 7 | 3 | 6 | 3 |
| user-04 | 2 | 8 | 4 | 8 | 2 |
| user-05 | 3 | 6 | 3 | 5 | 2 |
| user-06 | 3 | 6 | 2 | 6 | 2 |

For this workload, retrieval alone has the highest strict accuracy and lowest measured median request time. Hybrid yields the same raw facts and paired unseen-domain outcomes as retrieval. Its two additional strict failures come from malformed factual replies. LoRA without retrieval offers a smaller input and a faster single scoring pass. Its main quality gains are over the frozen no-history baseline, and its advantage depends on the answer readout.

### What the answers reveal

- On user-02's planning-day query, retrieval and hybrid cite the latest dated observation and answer Thursday. LoRA and the baseline answer Unknown. This checks use of new evidence.
- On the uncertain travel query, retrieval and hybrid use the required Unknown label for all six users. User-02's LoRA gives a reasonable uncertainty explanation but emits JSON null. This case separates the explanation from contract compliance.
- On the featured project for user-02, every arm picks the cache simulator. Retrieval and hybrid reference relevant hands-on preferences, yet their explanations fail to resolve the reference trade-off in favor of GPU benchmarking. See the [raw demo replies](phase5-demo.md) for the wording.

The comparisons are descriptive. The 60 cases come from six authored profiles, and the ten tasks per profile share information. A stronger compute claim would require synchronized prefill and decode timers on interleaved trials with matched output budgets. A broader answer-quality claim would require ratings of support, completeness, and usefulness across varied prompts.
