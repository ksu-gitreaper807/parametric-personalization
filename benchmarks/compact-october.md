# Joint compute, context, and answers pilot

36 October questions per arm on Tesla T4. The [prospective protocol](../docs/joint-study.md) defines the gates and the measured intervals.

| Policy | Prompt tokens | Generated tokens | CUDA generation (s) | Request sum (s) | Median request (s) | Strict | Recovered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full retrieval | 14,967 | 3,228 | 108.895 | 109.913 | 3.064 | 27/36 | 28/36 |
| Compact retrieval | 8,254 | 4,402 | 150.363 | 151.366 | 4.203 | 0/36 | 0/36 |
| Compact hybrid | 8,254 | 4,234 | 183.091 | 183.179 | 5.075 | 1/36 | 1/36 |

## Paired effects against full retrieval

| Policy | Median prompt tokens freed | Window freed | Median request delta (s) | Recovered wins | Recovered ties | Recovered losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact retrieval | 200.0 | 0.610 percentage points | +0.990 | 0 | 8 | 28 |
| Compact hybrid | 200.0 | 0.610 percentage points | +2.097 | 0 | 9 | 27 |

## Quality by task

| Task | Full retrieval | Compact retrieval | Compact hybrid |
| --- | ---: | ---: | ---: |
| calibration | 6/6 | 0/6 | 0/6 |
| factual recall | 6/6 | 0/6 | 1/6 |
| generalization | 13/18 | 0/18 | 0/18 |
| temporal adaptation | 3/6 | 0/6 | 0/6 |

## Joint gate

| Policy | Context saved | Compute saved | Better answers | All three |
| --- | --- | --- | --- | --- |
| Compact retrieval | pass | fail | fail | fail |
| Compact hybrid | pass | fail | fail | fail |

## Adapter amortization

Compact hybrid adds 42.14 seconds of recorded initial adapter loading and prior training-loop time across six profiles. The projected wall-time break-even is no payback at the observed serving cost. This uses the same request mix and excludes future retraining, model startup, and calibration.
Including this one-time cost, the observed workload totals 225.32 seconds for compact hybrid and 109.91 seconds for full retrieval.
