# Frequency-weighted coding-agent sweep

90 held-out actions per arm on Tesla T4. The same one-forward option selector and fixture execution check serve every arm. The frozen checkpoint hash is unchanged.

| Policy | Macro F1 | Micro F1 | Verified actions | Input tokens | GPU (s) | Request (s) | Median request (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frozen | 0.560 | 0.433 | 39/90 | 8,977 | 3.333 | 3.417 | 32.9 |
| retrieval-full | 0.926 | 0.889 | 80/90 | 29,966 | 6.685 | 6.847 | 74.7 |
| retrieval-compact | 0.778 | 0.733 | 66/90 | 13,267 | 3.869 | 3.972 | 43.8 |
| lora | 0.896 | 0.833 | 75/90 | 8,977 | 3.054 | 3.127 | 32.3 |
| lora-flat | 0.896 | 0.833 | 75/90 | 8,977 | 3.524 | 3.616 | 38.2 |
| hybrid | 0.990 | 0.978 | 88/90 | 9,772 | 3.338 | 3.428 | 38.4 |
| hybrid-flat | 0.990 | 0.978 | 88/90 | 9,772 | 3.221 | 3.306 | 34.5 |

Macro F1 averages actual classes with support. Misfires into other classes still count as false negatives. Micro F1 is action classification accuracy. Fixture success separately runs the bounded action check.

## Held-out comparisons

| Candidate | Reference | Better F1 and execution | Faster GPU and requests | Less context |
| --- | --- | --- | --- | --- |
| lora | retrieval-full | no | yes | yes |
| lora | retrieval-compact | yes | yes | yes |
| lora | lora-flat | no | yes | no |
| hybrid | retrieval-full | yes | yes | yes |
| hybrid | retrieval-compact | yes | yes | yes |
| hybrid | hybrid-flat | no | no | no |

| Candidate vs compact retrieval | Macro F1 delta | Candidate-only successes | Ties | Reference-only successes |
| --- | ---: | ---: | ---: | ---: |
| lora | +0.119 | 24 | 51 | 15 |
| hybrid | +0.213 | 24 | 64 | 2 |

## F1 by true role

| Role | Support | frozen | retrieval-full | retrieval-compact | lora | lora-flat | hybrid | hybrid-flat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 18 | 0.385 | 0.667 | 0.692 | 0.435 | 0.435 | 1.000 | 1.000 |
| current-check | 18 | 0.560 | 1.000 | 0.800 | 1.000 | 1.000 | 1.000 | 1.000 |
| expected-report | 18 | 0.500 | 1.000 | 0.560 | 0.971 | 0.971 | 0.971 | 0.971 |
| owned-edit | 18 | 0.714 | 1.000 | 0.839 | 0.971 | 0.971 | 0.971 | 0.971 |
| regression-first | 9 | 0.533 | 0.941 | 0.875 | 1.000 | 1.000 | 1.000 | 1.000 |
| reproduce-first | 9 | 0.667 | 0.947 | 0.900 | 1.000 | 1.000 | 1.000 | 1.000 |

## Development sweep

19 configurations ranked on three separate repos.
- retrieval-compact: `retrieval-1`
- lora: `typed-s0.65-b0.5-k0`
- hybrid: `typed-s0.65-b0.5-k1-fallback`

## Frequency effect

Holding the prompt, component and competing choices fixed, the highest mention dose raises the correct option's margin compared with the lowest dose for 6/24 components.

Median high-minus-low margin change: -2.078125. All measured doses are nondecreasing for 4/24 components. The component multiplier is monotone up to its cap. Model scores are measured separately.

| Concept | Improved / tested | Median margin change |
| --- | ---: | ---: |
| implementation | 2/6 | -0.984 |
| report | 2/6 | -3.172 |
| verify | 2/6 | -3.195 |
| workflow | 0/6 | -2.602 |

## One-time costs

Component training takes 127.00 seconds for the test cohort. The table times warmed requests. Merge time is captured separately.
- lora: 0.302 seconds to compose and merge. Projected wall-time break-even against compact retrieval is about 13,550 matched requests.
- hybrid: 0.319 seconds to compose and merge. Projected wall-time break-even against compact retrieval is about 21,052 matched requests.

## Confusion matrices

Rows are true roles and columns are predicted roles, in the same order for every arm. Extra columns capture unsupported, foreign, and obsolete choices.

### frozen

| True / predicted | abstain | current-check | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 5 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 7 |
| current-check | 3 | 7 | 0 | 2 | 6 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 6 | 4 | 0 | 8 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 0 | 8 | 0 | 0 | 10 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 5 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 7 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### retrieval-full

| True / predicted | abstain | current-check | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 9 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 8 |
| current-check | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 1 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### retrieval-compact

| True / predicted | abstain | current-check | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| current-check | 6 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 6 | 0 | 7 | 0 | 0 | 5 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 4 | 0 | 0 | 1 | 0 | 0 | 13 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 2 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### lora

| True / predicted | abstain | current-check | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 5 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 7 |
| current-check | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 17 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 0 | 1 | 0 | 0 | 17 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### lora-flat

| True / predicted | abstain | current-check | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 5 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 7 |
| current-check | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 17 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 0 | 1 | 0 | 0 | 17 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### hybrid

| True / predicted | abstain | current-check | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| current-check | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 17 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 0 | 1 | 0 | 0 | 17 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### hybrid-flat

| True / predicted | abstain | current-check | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| current-check | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 17 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 0 | 1 | 0 | 0 | 17 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
