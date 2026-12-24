# Frequency-weighted coding-agent sweep

90 held-out actions per arm on Tesla T4. The same one-forward option selector and fixture execution check serve every arm. The frozen checkpoint hash is unchanged.

| Policy | Macro F1 | Micro F1 | Verified actions | Input tokens | GPU (s) | Request (s) | Median request (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frozen | 0.533 | 0.422 | 38/90 | 9,033 | 2.998 | 3.068 | 32.0 |
| retrieval-full | 0.949 | 0.911 | 82/90 | 30,109 | 6.703 | 6.839 | 75.5 |
| retrieval-compact | 0.799 | 0.733 | 66/90 | 13,400 | 3.885 | 3.974 | 43.7 |
| lora | 0.892 | 0.811 | 73/90 | 9,033 | 2.913 | 2.980 | 31.3 |
| lora-flat | 0.926 | 0.867 | 78/90 | 9,033 | 2.990 | 3.056 | 31.7 |
| hybrid | 0.966 | 0.944 | 85/90 | 13,400 | 3.710 | 3.805 | 42.7 |
| hybrid-flat | 0.990 | 0.978 | 88/90 | 13,400 | 3.809 | 3.900 | 43.1 |

Macro F1 averages actual classes with support. Misfires into other classes still count as false negatives. Micro F1 is action classification accuracy. Fixture success separately runs the bounded action check.

## Held-out comparisons

| Candidate | Reference | Better F1 and execution | Faster GPU and requests | Less context |
| --- | --- | --- | --- | --- |
| lora | retrieval-full | no | yes | yes |
| lora | retrieval-compact | yes | yes | yes |
| lora | lora-flat | no | yes | no |
| hybrid | retrieval-full | yes | yes | yes |
| hybrid | retrieval-compact | yes | yes | no |
| hybrid | hybrid-flat | no | yes | no |

| Candidate vs compact retrieval | Macro F1 delta | Candidate-only successes | Ties | Reference-only successes |
| --- | ---: | ---: | ---: | ---: |
| lora | +0.092 | 22 | 53 | 15 |
| hybrid | +0.167 | 21 | 67 | 2 |

## F1 by true role

| Role | Support | frozen | retrieval-full | retrieval-compact | lora | lora-flat | hybrid | hybrid-flat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 18 | 0.552 | 0.750 | 0.708 | 0.593 | 0.615 | 0.944 | 0.971 |
| current-check | 18 | 0.560 | 0.941 | 0.800 | 0.941 | 1.000 | 1.000 | 1.000 |
| expected-report | 18 | 0.500 | 1.000 | 0.560 | 0.875 | 0.941 | 0.909 | 0.971 |
| owned-edit | 18 | 0.615 | 1.000 | 0.839 | 1.000 | 1.000 | 1.000 | 1.000 |
| regression-first | 9 | 0.571 | 1.000 | 0.941 | 1.000 | 1.000 | 1.000 | 1.000 |
| reproduce-first | 9 | 0.400 | 1.000 | 0.947 | 0.941 | 1.000 | 0.941 | 1.000 |

## Development sweep

40 configurations ranked on three separate repos.
- retrieval-compact: `retrieval-1`
- lora: `typed-s0.65-b0.5-k0`
- hybrid: `typed-s0.65-b0.5-k1`

## Frequency effect

Holding the prompt, component and competing choices fixed, the highest mention dose raises the correct option's margin compared with the lowest dose for 8/24 components.

Median high-minus-low margin change: -1.046875. All measured doses are nondecreasing for 2/24 components. The component multiplier is monotone up to its cap. Model scores are measured separately.

| Concept | Improved / tested | Median margin change |
| --- | ---: | ---: |
| implementation | 3/6 | -1.750 |
| report | 2/6 | -0.738 |
| verify | 1/6 | -1.367 |
| workflow | 2/6 | -3.484 |

## One-time costs

Component training takes 127.31 seconds for the test cohort. The table times warmed requests. Merge time is captured separately.
- lora: 0.310 seconds to compose and merge. Projected wall-time break-even against compact retrieval is about 11,549 matched requests.
- hybrid: 0.315 seconds to compose and merge. Projected wall-time break-even against compact retrieval is about 67,746 matched requests.

## Confusion matrices

Rows are true roles and columns are predicted roles, in the same order for every arm. Extra columns capture unsupported, foreign, and obsolete choices.

### frozen

| True / predicted | abstain | compile-only | current-check | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 8 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 4 |
| compile-only | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| current-check | 3 | 1 | 7 | 0 | 3 | 4 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 0 | 6 | 6 | 0 | 6 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 8 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 3 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 3 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### retrieval-full

| True / predicted | abstain | compile-only | current-check | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 |
| compile-only | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| current-check | 2 | 0 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### retrieval-compact

| True / predicted | abstain | compile-only | current-check | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 17 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| compile-only | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| current-check | 3 | 1 | 12 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 5 | 0 | 0 | 7 | 3 | 0 | 3 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 13 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 1 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### lora

| True / predicted | abstain | compile-only | current-check | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 8 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 4 |
| compile-only | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| current-check | 0 | 1 | 16 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 0 | 14 | 3 | 0 | 1 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| reproduce-first | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### lora-flat

| True / predicted | abstain | compile-only | current-check | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 8 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 4 |
| compile-only | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| current-check | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 0 | 16 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### hybrid

| True / predicted | abstain | compile-only | current-check | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 17 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| compile-only | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| current-check | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 0 | 15 | 2 | 0 | 1 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| reproduce-first | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### hybrid-flat

| True / predicted | abstain | compile-only | current-check | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 17 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| compile-only | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| current-check | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 0 | 17 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
