# Selective coding knowledge on HarborOps

The [first HarborOps run](harbor-holdout.md) matched coding prompts exactly and varied how often LoRA weights were updated. This follow-up varies how the same maintenance knowledge reaches the coding model. It evaluates the 32 features across the eight original modules, the 192 private feature cases, and the 12 original application scenarios. Six additional application scenarios and 20 seeded order lifecycles exercise fresh orders, dates, stock quantities and routing data. These later tests are authored while model generation is running and executed separately during the audit.

The [T4 results](../benchmarks/harbor-selective-t4.md) record the three-way application comparison and the policy swap. The [L4 results](../benchmarks/harbor-selective-l4.md) cover the 7B application releases.

| Arm | Model input on the initial attempt | Parameter update |
|---|---|---|
| Retrieval | Compact feature request with approved module guidance and two older implementations | Frozen |
| Frozen short | Compact feature request | Frozen |
| Selective short | Same compact feature request as frozen short | One LoRA write from the selected history |

The compact request includes the full feature contract, available helpers, and one independently authored public smoke check. A rejected patch or failed public smoke check triggers one repair in every arm. Repairs use the earlier response and public feedback. Application tests run against the selected patches together in the original SQLite scaffold. The public check examples and maintenance programs have separate function signatures or inputs from the locked code tasks. Each arm uses the same code-specialized checkpoint and decoding protocol. [Qwen2.5-Coder-3B-Instruct revision](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct/tree/488639f1ff808d1d3d0ba301aef8c11461451ec5)

The maintenance archive contains a retained, recent preview and legacy record per module. The selector learns to predict future retention from earlier use counts, validation results and rollback evidence. It trains on synthetic source histories and calibrates a write threshold on a separate development split. InfoNCE ranks durable records above same-module alternatives. A BCE gate shares the exact inputs and supplies a write-selection comparison. The preselected InfoNCE arm writes at most one record per module. The baseline retrieves a curator-approved record for the module, so a gate error does not weaken retrieval.

The writer uses supervised code completions from earlier maintenance tasks and brief guidance summaries. Those earlier functions have different signatures from the application patches. It trains the query and value projection deltas and merges the resulting LoRA weights before serving. None of the hidden checks, gold release sources or generated benchmark patches enters training or repair. The format and the engineering examples both contribute to the training objective.

## Verification

Report archived record selections, input tokens for initial requests and all repairs, output tokens, write and merge time, generation and public-check time, and exact per-scenario outcomes. Judge whether the shorter arm preserves application behavior by checking the original and fresh integration scenarios as well as the feature suite. Compare it with frozen short to see what the weight write adds at identical initial prompt length. The replay verifies the selected writes, public attempts, accepted patches, and original private scores from the retained responses. It independently executes the fresh application scenarios.

```sh
python -m personalization.harbor_selective --output-dir runs/harbor-selective-t4
python -m personalization.harbor_selective_results runs/harbor-selective-t4/result.json
python -m unittest discover -s tests
```

A second backbone runs the same 32-task protocol on an L4. It uses the same task text, write gate settings, repair budget, and application checks. The independent audit runs both seeded lifecycle sets on each release. [Qwen2.5-Coder-7B-Instruct revision](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/tree/c03e6d358207e414f1eca0bb1891e29f1db0e242)

```sh
python -m personalization.harbor_selective --model configs/qwen-coder-l4.json \
  --output-dir runs/harbor-selective-l4
python -m personalization.harbor_selective_results runs/harbor-selective-l4/result.json
```

## Policy swap control

In a second experiment two deployments adopt different reference separators, express distances, billing increments, and route preparation times. Those four values appear in their historical records and prior maintenance completions. Both deployments use the same short prompts to write four changed functions. A compact retrieval arm places one relevant value in each prompt. A frozen short arm and a swapped adapter provide controls for the source of the values.

The unchanged 28 functions are the verified reference versions in this diagnostic. This isolates the effects of the four newly generated policy implementations in the assembled application. The audit runs 20 feature probes and eight order, routing and persistence scenarios per deployment. It reruns each selected adapter against the other deployment's expectations using the same generated patches.

```sh
python -m personalization.harbor_policy_study --output-dir runs/harbor-policy-t4
python -m personalization.harbor_policy_results runs/harbor-policy-t4/result.json
```

## Contract repair continuation

A continuation starts from each first release and resolves public contract failures with up to four additional candidates per feature. It offers three public input and output examples, uses one greedy attempt and then seeded sampling, and replaces a patch only when it passes more public examples. Public probes isolate dependencies using their published reference behavior. After selection, the assembled application uses each arm's generated functions together. Evaluation includes 30 new order lifecycles that neither generate repair feedback nor select candidates. Cumulative serving totals include both original attempts and the continuation.

```sh
python -m personalization.harbor_verify_study --baseline runs/harbor-selective-t4/result.json \
  --checkpoint runs/harbor-selective-t4/selective.safetensors --output-dir runs/harbor-contract-repair-t4
python -m personalization.harbor_verify_results runs/harbor-contract-repair-t4/result.json \
  runs/harbor-selective-t4/result.json --adapter runs/harbor-selective-t4/selective.safetensors
```
