# Outcome-trained writes for coding agents

20 paired decisions on 4 unseen fixtures on Tesla T4. Verification and patch routing run repository unit tests. Artifact placement is checked on disk. Workflow and uncertainty use fixture contracts. The [protocol](../docs/outcome-trained-writes.md) defines the bounded action catalog.

| Arm | Successful actions | Executable cases | Input tokens | Output tokens | CUDA generation (s) | Request time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frozen | 2/20 | 0/12 | 1,760 | 396 | 13.492 | 13.525 |
| retrieval | 13/20 | 9/12 | 6,398 | 399 | 12.574 | 12.622 |
| all-writes | 13/20 | 9/12 | 1,760 | 234 | 7.321 | 7.351 |
| outcome-bce | 14/20 | 10/12 | 1,760 | 273 | 10.112 | 10.154 |
| outcome-infonce | 14/20 | 10/12 | 1,760 | 273 | 9.191 | 9.227 |
| oracle-write | 14/20 | 10/12 | 1,760 | 273 | 9.020 | 9.051 |

## Results by action

| Action | frozen | retrieval | all-writes | outcome-bce | outcome-infonce | oracle-write |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| implementation | 0/4 | 1/4 | 3/4 | 3/4 | 3/4 | 3/4 |
| verify | 0/4 | 4/4 | 2/4 | 4/4 | 4/4 | 4/4 |
| report | 0/4 | 4/4 | 4/4 | 3/4 | 3/4 | 3/4 |
| workflow | 2/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| filter | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |

## Joint serving gate

| Learned mode | Less context | Less compute | Better outcome | All three |
| --- | --- | --- | --- | --- |
| outcome-bce | pass | pass | pass | pass |
| outcome-infonce | pass | pass | pass | pass |

## Write selection and one-time cost

| Mode | Useful records selected | Failed-action or irrelevant records selected | Literal writer training (s) |
| --- | ---: | ---: | ---: |
| all-writes | 16 | 16 | 45.47 |
| outcome-bce | 16 | 0 | 25.33 |
| outcome-infonce | 16 | 0 | 25.33 |
| oracle-write | 16 | 0 | 25.33 |

- outcome-bce: 28.51 seconds for fixture labeling, gate training, and literal writes. The measured request mix implies 232 comparable requests across these repositories, assuming stable timings and no rewrites.
- outcome-infonce: 28.77 seconds for fixture labeling, gate training, and literal writes. The measured request mix implies 170 comparable requests across these repositories, assuming stable timings and no rewrites.

The serving table excludes offline training and execution of the proposed action. CUDA generation time is a timing proxy. Oracle-write is a diagnostic with held-out fixture outcomes available to its selector. It cannot qualify as a learned deployment arm.

Serving groups each repo and arm to merge its adapter into the frozen layers once. Arm order is randomized per repo. Merge time is included in the one-time cost. The base weights are restored after each group.
