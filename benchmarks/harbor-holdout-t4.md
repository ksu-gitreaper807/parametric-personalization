# HarborOps full-context update benchmark

Fixed LoRA led the hidden feature checks with **91/192**, followed by full-window LoRA at **86/192** and frozen weights at **78/192**. All three assembled releases passed **1/12** integration scenarios. Updating at every full context increased measured compute time at the same input budget.

## Matched run

The three arms used the same Qwen2.5-1.5B-Instruct checkpoint, Tesla T4, greedy decoding, starter code, and 32 feature prompts. The raw and tokenized prompt hashes match across arms for each task. Each arm also prefilled the same four archived token sequences. The runtime measured **32,768 cache positions per fill** and **131,072 archive tokens per arm**. Each arm used **82,652 coding input tokens** across the 32 tasks, with a maximum of **2,601** tokens in an individual coding prompt.

The learned arms shared the first rank-4 LoRA update. The full-window arm updated again after each of the next three fills. Each write trained on six evenly spaced 160-token sequences from the just-filled window and continued from the preceding learned parameters. The four checkpoint hashes changed in sequence and the base checkpoint hash matched before and after the run. Each serialized adapter is 2,191,000 bytes. The [protocol](../docs/harbor-holdout.md) describes training and evaluation. The [raw record](harbor-holdout-t4.json) contains the archives, responses, patch sources, test outcomes, timings, and hashes.

The independent replay rebuilt the tokenized archives and prompts with the pinned tokenizer, verified all four serialized checkpoint digests, and reproduced all three releases' test outcomes. The checkpoints and 72 accepted patch files are available in the local [run directory](../runs/harbor-holdout-t4/).

## Executable quality

| Arm | Accepted patches /32 | Fully passing features /32 | Hidden unit checks /192 | Application scenarios /12 |
|---|---:|---:|---:|---:|
| Frozen | 22 | 6 | 78 | 1 |
| Fixed LoRA | 23 | 9 | 91 | 1 |
| Full-window LoRA | 27 | 8 | 86 | 1 |

| Arm | Milestone 1 /66 | Milestone 2 /66 | Milestone 3 /60 |
|---|---:|---:|---:|
| Frozen | 28 | 36 | 14 |
| Fixed LoRA | 40 | 37 | 14 |
| Full-window LoRA | 37 | 27 | 22 |

Full-window LoRA won 10 features, tied 15, and lost seven against frozen weights, using the number of hidden checks passed per feature. Against fixed LoRA it won six, tied 21, and lost five, with fewer total checks passed. It passed all six `unique_events` cases, where both other arms scored zero. It passed one `quote_total` case and zero `arrival_minute` cases, where fixed LoRA passed six each.

All three releases passed the inventory-shortage scenario. All three attempted to use `math.ceil` outside the supplied function environment in `weight_bands`, which left a required shipping feature absent and blocked order launch. Several integration scenarios depend on that launch path. The known-good reference release passed all 192 hidden unit checks and all 12 integration scenarios through the same evaluator. Counts describe one run on a synthetic application with a prebuilt scaffold and one generation attempt per feature.

A post-run diagnostic substituted only the reference `weight_bands` implementation. The frozen and fixed releases then passed 3/12 integration scenarios each, and the full-window release passed 1/12. The full-window patch for `available_units` used `min(available, 0)`, reducing positive stock to zero and rejecting an in-stock order. The scores above use each model's original patches.

## Compute and context

| Arm | Output tokens | Archive prefill s | Generation CUDA s | Update s | Sum of measured phases s |
|---|---:|---:|---:|---:|---:|
| Frozen | 6,566 | 69.60 | 259.47 | 0.00 | 329.07 |
| Fixed LoRA | 6,919 | 68.77 | 268.99 | 1.20 | 338.97 |
| Full-window LoRA | 7,092 | 67.78 | 284.22 | 3.66 | 355.66 |

Full-window LoRA spent **5.7%** more CUDA generation time and **4.9%** more summed measured time than fixed LoRA. It emitted 173 more tokens and spent 2.45 more seconds on parameter optimization. The per-fill write times were 1.202, 0.783, 0.822, and 0.848 seconds. The phase sum combines synchronized prefill wall time, generation CUDA time, and synchronized update wall time. Model loading, weight merging, export, and decoding text from the returned tokens fall outside the sum.

The exact prompt match yields **zero input-token savings** by design.
