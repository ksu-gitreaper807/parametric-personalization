# Joint compute, context, and answers pilot

36 November questions per arm on Tesla T4. The [prospective protocol](../docs/joint-study.md) defines the gates and the measured intervals.

| Policy | Prompt tokens | Generated tokens | CUDA generation (s) | Request sum (s) | Median request (s) | Strict | Recovered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full retrieval | 15,136 | 2,828 | 99.144 | 100.204 | 2.664 | 32/36 | 34/36 |
| Compact retrieval | 8,110 | 3,088 | 108.232 | 109.366 | 2.678 | 32/36 | 32/36 |
| Compact hybrid | 8,110 | 2,437 | 111.837 | 111.930 | 2.999 | 32/36 | 32/36 |

## Paired effects against full retrieval

| Policy | Median prompt tokens freed | Window freed | Median request delta (s) | Recovered wins | Recovered ties | Recovered losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact retrieval | 213.5 | 0.652 percentage points | +0.333 | 0 | 34 | 2 |
| Compact hybrid | 213.5 | 0.652 percentage points | -0.001 | 0 | 34 | 2 |

## Quality by task

| Task | Full retrieval | Compact retrieval | Compact hybrid |
| --- | ---: | ---: | ---: |
| calibration | 6/6 | 6/6 | 6/6 |
| factual recall | 6/6 | 6/6 | 6/6 |
| generalization | 16/18 | 14/18 | 14/18 |
| temporal adaptation | 6/6 | 6/6 | 6/6 |

## Joint gate

| Policy | Context saved | Compute saved | Better answers | All three |
| --- | --- | --- | --- | --- |
| Compact retrieval | pass | fail | fail | fail |
| Compact hybrid | pass | fail | fail | fail |

## Adapter amortization

Compact hybrid adds 42.25 seconds of recorded initial adapter loading and prior training-loop time across six profiles. The projected wall-time break-even is no payback at the observed serving cost. This uses the same request mix and excludes future retraining, model startup, and calibration.
Including this one-time cost, the observed workload totals 154.18 seconds for compact hybrid and 100.20 seconds for full retrieval.
