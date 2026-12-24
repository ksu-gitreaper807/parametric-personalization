# HarborOps selective LoRA follow-up

The selective adapter improved individual feature correctness while reducing context and serving time. The first assembled releases still failed ordinary order lifecycles. A policy swap confirmed that some project-specific values reached generated code through the learned weights. [Protocol](../docs/harbor-selective.md)

## Generating all 32 features

| Arm | Initial input tokens | Input tokens with repairs | Output tokens | Serving seconds | Hidden checks /192 | Application scenarios /12 | Fresh scenarios /6 | Order lifecycles /20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Retrieval | 11,944 | 15,920 | 3,096 | 163.38 | 147 | 0 | 1 | 0 |
| Frozen short | 7,955 | 12,199 | 2,865 | 153.49 | 141 | 1 | 1 | 0 |
| Selective short | 7,955 | 11,874 | 2,125 | 120.10 | 150 | 1 | 1 | 0 |

Selective short used **25.4% fewer input tokens** and **26.5% less serving time** than retrieval, including the permitted public repairs. At identical initial prompts, it passed nine more hidden checks than frozen short. It produced 32 acceptable function definitions, of which 18 cleared every hidden feature case. Retrieval passed every hidden case for 18 features and accepted 29 definitions. Both short arms passed the stock-shortage scenario, and all arms passed the fresh scheduling-gap scenario. Each release failed ordinary order lifecycles. For example, the selective code multiplied values already in cents by 100 in `quote_total` and returned complete rows where `sort_stops` required IDs.

The selector and writer cost 2.41 and 38.92 seconds respectively. Serving time includes measured generation, public checking and three merge operations. The three merges took 0.076 seconds. Counting selector and writer setup once, selective short used 161.42 measured seconds versus 163.38 for retrieval. Model loading, experiment orchestration and final hidden scoring are outside those measurements. This was one seeded run with a frozen Qwen2.5-Coder-3B-Instruct backbone on a Tesla T4. Both write gates selected the same eight records. The downstream results measure the selected write and do not isolate an InfoNCE benefit. [Raw 32-feature run](harbor-selective-t4.json)

## Swapping deployment policies

| Arm | Copper hidden checks /20 | Indigo hidden checks /20 | Input tokens across both |
|---|---:|---:|---:|
| Retrieval | 10 | 15 | 1,789 |
| Frozen short | 5 | 5 | 1,698 |
| Selective short | 12 | 11 | 1,698 |
| Swapped short | 7 | 7 | 1,698 |

The short prompts were identical across deployments. The correctly paired adapter passed all reference-separator and express-threshold cases in both deployments. Swapping the adapters reduced those scores. The generated billing and route-preparation functions still had errors that blocked integration. All four arms scored 0/8 in both deployments. The 28 unchanged functions came from the reference implementation for this diagnostic. [Raw policy swap](harbor-policy-t4.json)

## Public contract repair

| Arm | Cumulative input tokens | Cumulative serving seconds | Hidden checks /192 | Original scenarios /12 | Fresh scenarios /6 | New lifecycles /30 |
|---|---:|---:|---:|---:|---:|---:|
| Retrieval | 33,235 | 323.47 | 167 | 1 | 1 | 0 |
| Frozen short | 28,578 | 378.16 | 158 | 1 | 1 | 0 |
| Selective short | 26,051 | 239.73 | 153 | 1 | 1 | 0 |

The added repairs improved the individual feature scores of all three releases. Retrieval gained 20 checks and selective short gained three. Selective short used **21.6% fewer input tokens** and **25.9% less serving time** across both stages. All three arms passed the original stock-shortage and fresh scheduling-gap scenarios. Each release failed all 30 new order lifecycles. The 3B run therefore supports an efficiency gain with mixed feature-quality results and leaves the assembled-application benefit unproven. [Raw repair continuation](harbor-contract-repair-t4.json)
