# Frequency-weighted coding-agent sweep

90 held-out actions per arm on Tesla T4. The same one-forward option selector and fixture execution check serve every arm. The frozen checkpoint hash is unchanged.

| Policy | Macro F1 | Micro F1 | Verified actions | Input tokens | GPU (s) | Request (s) | Median request (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frozen | 0.583 | 0.500 | 45/90 | 8,976 | 3.478 | 3.571 | 38.4 |
| retrieval-full | 0.965 | 0.944 | 85/90 | 29,946 | 6.556 | 6.749 | 74.1 |
| retrieval-compact | 0.789 | 0.744 | 67/90 | 13,268 | 3.797 | 3.903 | 43.9 |
| lora | 0.957 | 0.911 | 82/90 | 8,976 | 3.135 | 3.218 | 32.4 |
| lora-flat | 0.957 | 0.911 | 82/90 | 8,976 | 3.124 | 3.201 | 32.1 |
| hybrid | 0.990 | 0.978 | 88/90 | 9,768 | 3.425 | 3.523 | 38.4 |
| hybrid-flat | 0.990 | 0.978 | 88/90 | 9,768 | 3.261 | 3.354 | 38.5 |

Macro F1 averages actual classes with support. Misfires into other classes still count as false negatives. Micro F1 is action classification accuracy. Fixture success separately runs the bounded action check.

## Held-out comparisons

| Candidate | Reference | Better F1 and execution | Faster GPU and requests | Less context |
| --- | --- | --- | --- | --- |
| lora | retrieval-full | no | yes | yes |
| lora | retrieval-compact | yes | yes | yes |
| lora | lora-flat | no | no | no |
| hybrid | retrieval-full | yes | yes | yes |
| hybrid | retrieval-compact | yes | yes | yes |
| hybrid | hybrid-flat | no | no | no |

| Candidate vs compact retrieval | Macro F1 delta | Candidate-only successes | Ties | Reference-only successes |
| --- | ---: | ---: | ---: | ---: |
| lora | +0.168 | 21 | 63 | 6 |
| hybrid | +0.201 | 21 | 69 | 0 |

## F1 by true role

| Role | Support | frozen | retrieval-full | retrieval-compact | lora | lora-flat | hybrid | hybrid-flat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 18 | 0.686 | 0.848 | 0.706 | 0.800 | 0.800 | 1.000 | 1.000 |
| current-check | 18 | 0.615 | 1.000 | 0.800 | 1.000 | 1.000 | 1.000 | 1.000 |
| expected-report | 18 | 0.286 | 1.000 | 0.615 | 1.000 | 1.000 | 1.000 | 1.000 |
| owned-edit | 18 | 0.800 | 1.000 | 0.839 | 0.941 | 0.941 | 0.941 | 0.941 |
| regression-first | 9 | 0.556 | 0.941 | 0.875 | 1.000 | 1.000 | 1.000 | 1.000 |
| reproduce-first | 9 | 0.556 | 1.000 | 0.900 | 1.000 | 1.000 | 1.000 | 1.000 |

## Development sweep

49 configurations ranked on three separate repos.
- retrieval-compact: `retrieval-1`
- lora: `typed-s0.4-b0.25-k0`
- hybrid: `typed-s0.4-b0.25-k1-fallback`

## Frequency effect

Holding the prompt, component and competing choices fixed, the highest mention dose raises the correct option's margin compared with the lowest dose for 22/24 components.

Median high-minus-low margin change: 6.21875. All measured doses are nondecreasing for 22/24 components. The component multiplier is monotone up to its cap. Model scores are measured separately.

| Concept | Improved / tested | Median margin change |
| --- | ---: | ---: |
| implementation | 5/6 | +6.270 |
| report | 5/6 | +5.148 |
| verify | 6/6 | +3.797 |
| workflow | 6/6 | +9.031 |

## One-time costs

Component training takes 249.56 seconds for the test cohort. The table times warmed requests. Merge time is captured separately.
- lora: 0.303 seconds to compose and merge. Projected wall-time break-even against compact retrieval is about 32,818 matched requests.
- hybrid: 0.316 seconds to compose and merge. Projected wall-time break-even against compact retrieval is about 59,271 matched requests.

## Confusion matrices

Rows are true roles and columns are predicted roles, in the same order for every arm. Extra columns capture unsupported, foreign, and obsolete choices.

### frozen

| True / predicted | abstain | current-check | example-edit | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 12 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 2 |
| current-check | 5 | 8 | 0 | 0 | 3 | 2 | 0 | 0 | 0 | 0 | 0 |
| example-edit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 0 | 3 | 5 | 0 | 10 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 1 | 0 | 5 | 0 | 0 | 12 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 4 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 5 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### retrieval-full

| True / predicted | abstain | current-check | example-edit | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| current-check | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| example-edit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 0 | 0 | 0 |
| regression-first | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### retrieval-compact

| True / predicted | abstain | current-check | example-edit | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| current-check | 6 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| example-edit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 4 | 0 | 0 | 8 | 1 | 0 | 5 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 13 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 2 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### lora

| True / predicted | abstain | current-check | example-edit | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 12 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 2 |
| current-check | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| example-edit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 16 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### lora-flat

| True / predicted | abstain | current-check | example-edit | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 12 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 2 |
| current-check | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| example-edit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 16 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### hybrid

| True / predicted | abstain | current-check | example-edit | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| current-check | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| example-edit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 16 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### hybrid-flat

| True / predicted | abstain | current-check | example-edit | expected-report | foreign-action | legacy-check | other-report | owned-edit | regression-first | reproduce-first | unconfirmed-filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstain | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| current-check | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| example-edit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| expected-report | 0 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| foreign-action | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| legacy-check | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other-report | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| owned-edit | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 16 | 0 | 0 | 0 |
| regression-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| reproduce-first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| unconfirmed-filter | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
