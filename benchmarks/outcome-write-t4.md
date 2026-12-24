# Outcome-trained writes for coding agents

20 paired decisions on 4 unseen fixtures on Tesla T4. Verification and patch routing run repository unit tests. Artifact placement is checked on disk. Workflow and uncertainty use fixture contracts. The [protocol](../docs/outcome-trained-writes.md) defines the bounded action catalog.

| Arm | Successful actions | Executable cases | Input tokens | Output tokens | CUDA generation (s) | Request time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frozen | 2/20 | 0/12 | 1,760 | 396 | 12.974 | 13.006 |
| retrieval | 13/20 | 9/12 | 6,478 | 419 | 13.946 | 13.996 |
| all-writes | 10/20 | 7/12 | 1,760 | 229 | 9.088 | 9.136 |
| outcome-bce | 11/20 | 8/12 | 1,760 | 214 | 8.939 | 8.993 |
| outcome-infonce | 11/20 | 8/12 | 1,760 | 214 | 8.801 | 8.851 |
| oracle-write | 14/20 | 11/12 | 1,760 | 251 | 10.777 | 10.829 |

## Results by action

| Action | frozen | retrieval | all-writes | outcome-bce | outcome-infonce | oracle-write |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| implementation | 0/4 | 4/4 | 2/4 | 4/4 | 4/4 | 3/4 |
| verify | 0/4 | 4/4 | 1/4 | 0/4 | 0/4 | 4/4 |
| report | 0/4 | 1/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| workflow | 2/4 | 4/4 | 3/4 | 3/4 | 3/4 | 3/4 |
| filter | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |

## Joint serving gate

| Learned mode | Less context | Less compute | Better outcome | All three |
| --- | --- | --- | --- | --- |
| outcome-bce | pass | pass | fail | fail |
| outcome-infonce | pass | pass | fail | fail |

## Write selection and one-time cost

| Mode | Useful records selected | Failed-action or irrelevant records selected | Literal writer training (s) |
| --- | ---: | ---: | ---: |
| all-writes | 16 | 16 | 46.52 |
| outcome-bce | 12 | 0 | 20.49 |
| outcome-infonce | 12 | 0 | 20.49 |
| oracle-write | 16 | 0 | 25.91 |

- outcome-bce: 22.81 seconds for fixture labeling, gate training, and literal writes. The measured request mix implies 92 comparable requests across these repositories, assuming stable timings and no rewrites.
- outcome-infonce: 22.77 seconds for fixture labeling, gate training, and literal writes. The measured request mix implies 89 comparable requests across these repositories, assuming stable timings and no rewrites.

The serving table excludes offline training and execution of the proposed action. CUDA generation time is a timing proxy. Oracle-write is a diagnostic with held-out fixture outcomes available to its selector. It cannot qualify as a learned deployment arm.
