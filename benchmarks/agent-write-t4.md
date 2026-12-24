# Coding-agent selective-weight pilot

10 matched tool and workflow decisions on 2 unseen synthetic repositories. The experiment ran on Tesla T4 in float16. The frozen base hash is unchanged. Only retrieval includes history in the question prompt.

| Arm | Correct JSON + fields | Recovered answers | Median prompt tokens | GPU generation sum (s) | Request time sum (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| frozen | 1/10 | 1/10 | 109.0 | 39.625 | 39.646 |
| retrieval | 7/10 | 7/10 | 356.5 | 25.978 | 26.006 |
| all-records | 3/10 | 3/10 | 109.0 | 14.386 | 14.418 |
| learned-write | 4/10 | 4/10 | 109.0 | 14.313 | 14.341 |
| learned-write-infonce | 3/10 | 3/10 | 109.0 | 13.613 | 13.640 |

## What was written

| Repository | Arm | Retained | Skipped |
| --- | --- | --- | --- |
| repo-02 | all-records | ownership, legacy, report, debug-order, incidental, current, temporary, speculation, fixture, duplicate | None |
| repo-02 | learned-write | report, fixture, duplicate | ownership, legacy, debug-order, incidental, current, temporary, speculation |
| repo-02 | learned-write-infonce | report, current, speculation, fixture | ownership, legacy, debug-order, incidental, temporary, duplicate |
| repo-05 | all-records | ownership, legacy, report, debug-order, incidental, current, temporary, speculation, fixture, duplicate | None |
| repo-05 | learned-write | report, fixture, duplicate | ownership, legacy, debug-order, incidental, current, temporary, speculation |
| repo-05 | learned-write-infonce | report, debug-order, speculation, fixture | ownership, legacy, incidental, current, temporary, duplicate |

## InfoNCE comparison

Compared with learning the gate from answer loss and write cost alone, the InfoNCE arm wins 0 matched cases, ties 9, and loses 1.

| Training arm | Loop time (s) | Last mean answer loss | Last mean InfoNCE loss | Last mean records per episode |
| --- | ---: | ---: | ---: | ---: |
| all-records | 22.71 | 0.0896 | 0.0000 | 10.00 |
| learned-write | 17.68 | 0.1065 | 0.0000 | 2.90 |
| learned-write-infonce | 17.86 | 0.1037 | 0.5451 | 4.00 |

Adapter build time and the one-time training loop are separate from the request-time table. The GPU generation interval is a timing proxy. The benchmark scores proposed commands and workflow decisions. Establishing patch success requires execution-based evaluations.
