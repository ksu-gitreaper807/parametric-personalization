# HarborOps selective LoRA on the 7B coding model

On the assembled HarborOps release, selective LoRA improved executable behavior with shorter prompts. The short adapter arm passed **10/12 original scenarios and 5/6 fresh scenarios**, compared with **1/12 and 1/6** for targeted retrieval. It also passed **180/192** hidden feature checks. Ledger reconciliation blocked its full order lifecycles. [Protocol](../docs/harbor-selective.md) · [Raw record](harbor-selective-l4.json)

## Matched comparison

All three arms used the same pinned Qwen2.5-Coder-7B-Instruct model on an NVIDIA L4. Frozen short and selective short began with identical prompts. Retrieval received the approved maintenance record and older code examples for each task. The evaluator assembled each arm's output for all 32 features in the same Python and SQLite application. [Model revision](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/tree/c03e6d358207e414f1eca0bb1891e29f1db0e242)

| Arm | Accepted patches /32 | Hidden checks /192 | Original scenarios /12 | Fresh scenarios /6 | Order lifecycles /50 |
|---|---:|---:|---:|---:|---:|
| Retrieval | 29 | 148 | 1 | 1 | 0 |
| Frozen short | 29 | 158 | 3 | 1 | 0 |
| Selective short | 32 | 180 | 10 | 5 | 0 |

Selective short retained every scenario that retrieval passed and added 13 passes across the original and fresh suites. It passed 32 more feature checks than retrieval and 22 more than frozen short. Its release handled quoting, idempotent launch, stock shortages, conflicting order references, delivery, state rejection, cancellation, routing, and restart. It missed the original merged scheduling and duplicated-cash scenarios. All three failed the full order lifecycles. In the selective release, `cash_report` skipped deduplication and summed only negative day balances, so later ledger assertions failed even after a successful order and state transition.

| Arm | Initial prompt tokens | Input tokens with repairs | Longest request | Output tokens | Serving seconds |
|---|---:|---:|---:|---:|---:|
| Retrieval | 11,944 | 15,291 | 575 | 2,083 | 144.10 |
| Frozen short | 7,955 | 10,189 | 381 | 1,843 | 128.26 |
| Selective short | 7,955 | 9,119 | 431 | 1,558 | 110.38 |

Selective short used **40.4% fewer input tokens** and **23.4% less serving time** than retrieval. The peak input request fell from 575 to 431 tokens. The adapter needed three public repairs, compared with seven for each frozen arm. Serving includes generation, public checking and measured weight merges, which added 0.195 seconds for the selective release.

Selector training took 2.28 seconds and the adapter write took 38.47 seconds. Including both setup costs, the first 32-task comparison took **151.13 measured seconds** for selective short versus **144.10** for retrieval. The setup would break even at about 39 tasks at the observed mix and speed. This is a projection that assumes reuse of the learned weights. Results describe one seeded run on one synthetic application. The BCE and InfoNCE gates again chose the same records. [3B comparison and policy swap](harbor-selective-t4.md)

## Public contract repair continuation

| Arm | Further repair attempts | Cumulative input tokens | Cumulative serving seconds | Hidden checks /192 | Original scenarios /12 | Fresh scenarios /6 | New order lifecycles /30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Retrieval | 25 | 27,200 | 242.47 | 172 | 2 | 3 | 0 |
| Frozen short | 18 | 16,340 | 187.76 | 175 | 2 | 3 | 0 |
| Selective short | 9 | 12,770 | 143.95 | 182 | 10 | 5 | 0 |

Across both stages, selective short needed **53.1% fewer input tokens** and **40.6% less serving time** than retrieval. Including the selector and writer, cumulative measured time was **184.70 seconds versus 242.47**, a **23.8% reduction**. Adding the public contract examples increased feature scores in every arm. The selective arm still passed more assembled scenarios, and retrieval and frozen short passed the standalone ledger-restart scenario that the selective arm missed. The remaining selective `cash_report` implementation still skipped event deduplication and summed only negative day balances. All arms failed all 30 new full lifecycles. [Raw repair continuation](harbor-contract-repair-l4.json)
