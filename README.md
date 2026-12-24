# Parametric personalization

[Research archive and project conversation](https://ksu-gitreaper807.github.io/parametric-personalization/) · [Download experiment runs](https://github.com/ksu-gitreaper807/parametric-personalization/releases/tag/research-archive-v1)

This project compares retrieval with user-specific parameter updates on chronologically held-out synthetic interactions. The first milestone verifies frozen-model inference on a Colab T4.

See the [research report](docs/research-report.md) and [benchmark inventory](benchmarks/README.md) for the measured comparisons.
The [joint target protocol](docs/joint-study.md) tests whether a single policy can improve all three of compute, context, and answers against retrieval.
The [selective coding-agent adapter](docs/selective-agent-weights.md) learns which observations to convert into weights and isolates the effect of InfoNCE.
The [executable-outcome follow-up](docs/outcome-trained-writes.md) trains record selection from successful fixture actions and tests direct LoRA writes of literal commands and paths.
The [frequency-weighted action sweep](docs/frequency-sweep.md) compares the same coding-agent selector with frozen weights, retrieval, LoRA and hybrid memory.
The [HarborOps application holdout](docs/harbor-holdout.md) compares frozen, fixed and full-window LoRA on identical coding prompts and executes their assembled releases.
The [HarborOps selective-write follow-up](docs/harbor-selective.md) compares retrieval and short-prompt code generation with learned maintenance knowledge, then swaps competing project policies in the assembled application.

## Run Phase 1

Open [the Phase 1 notebook](notebooks/01_colab_inference.ipynb) in Colab and select a T4 runtime. To supply the local source, create the ZIP described in the notebook. On an existing CUDA machine with a compatible PyTorch installation, run:

```sh
python -m pip install -r requirements.txt
python -m personalization.smoke --output runs/phase1-t4.json
```

The [model config](configs/qwen-t4.json) pins the public [Qwen2.5-1.5B-Instruct revision](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) and records its Apache-2.0 license. FP16 reduces weight storage and matches the T4's native capabilities. Keeping the initial path unquantized isolates model loading and decoding from quantization dependencies. The smoke command uses greedy decoding after a short warm-up and records token counts, generation latency, and CUDA allocator peaks. Its feasibility gate is a nonempty completion with zero trainable model parameters on the target GPU.

The [recorded Colab run](benchmarks/phase1-t4.json) generated 33 tokens in 1.316 seconds after warm-up, with 2.89 GiB peak allocated by PyTorch and zero trainable parameters. This is one feasibility measurement. It does not estimate variability, training memory, or personalization quality.

## Smallest personalization experiment

After the smoke test, use at least two synthetic users with divergent priorities, training histories that predate all evaluation queries, and validation and test scenarios from separate domains. Reserve the REST API, CPU cache, and GPU matrix multiplication choice for a locked test case. Use the same frozen checkpoint, evaluation prompts, candidate order, and decoding settings across the four arms.

| Arm | Training history at inference | Learned update |
| --- | --- | --- |
| A · Baseline | None | None |
| B · Retrieval | Top matching training records | None |
| C · Parametric | None | Independently reloaded rank-4 adapter |
| D · Hybrid | Same records as B | Same adapter as C |

Give retrieval and adapter training access to the same training records. Strip user IDs from prompts and keep the adapter selection external to the prompt. Balance preferred option positions across cases and include a wrong-user adapter control, so a generic shift in response style cannot by itself establish personalization. Use validation to set retrieval and training hyperparameters, then score every arm on the same held-out cases.

Report paired per-user choice accuracy and margins on unseen domains, with factual recall, preference changes, calibration and unrelated tasks scored separately. Track input tokens, latency, GPU peaks, training time, and adapter bytes. The no-history contrast C versus A tests persistence. B versus C compares mechanisms, and D versus B and C tests complementarity. Treat small synthetic results as architecture evidence and preserve individual cases and seeds for replication.

## Dataset and scoring

Rebuild `data/synthetic-v1.json` with `python -m personalization.dataset`. Six profiles permute the three top-level priorities of understanding mechanisms, delivering usable projects, and benchmarking. The project-choice case combines mechanisms with measurement on the GPU option and uses a defined tie-break for the profile that values both. The labels reflect that synthetic construction. No human preference judgments are included.

Each user's training history contains dated decisions, structured preference observations, a specific project fact, and a changed planning preference. Validation and test use new domains and later dates. All users see the same task wording and option order. Evaluation passes only the prompt and optional retrieved training records to the model. Exact answer accuracy and response format compliance are reported separately. Analysis of reasoning and whether claims are supported requires reviewing the stored responses.

The retrieval arm uses inverse-frequency lexical overlap, confidence and status weights, and a stable-preference fallback. Date filtering prevents retrieval from future interactions. The evidence rendering preserves outdated and contradictory status where relevant, as well as the provenance of inferred claims. A lexical retriever is easy to audit and can miss semantic matches with little word overlap.

Run a paired validation pilot with:

```sh
python -m personalization.experiment --split validation --arms A B --output runs/validation-ab.json
python -m unittest discover -s tests -v
```

## Train and compare adapters

The [experiment notebook](notebooks/02_colab_personalization.ipynb) runs the following steps on a T4:

```sh
python -m personalization.dataset
python -m personalization.train --output-dir runs/sft-v1
python -m personalization.experiment --split test --arms A B C D W \
  --adapters runs/sft-v1 --output runs/sft-v1-test.json
```

Training masks prompt tokens and supervises the explicitly preferred choice and its rationale. The training manifests record per-epoch losses, resource usage, and fingerprints of all frozen tensors before and after training. The optional `configs/lora-preference.json` adds a reference-free pairwise loss on preferred versus rejected answer letters to the same SFT objective. This comparison isolates the incremental effect of adding a preference term. It keeps the model, examples, optimizer settings, and validation split fixed.

Evaluation loads saved adapters into a fresh base. A and B run on the bare model. C and D select the corresponding user's adapter, and W selects the next user's adapter. A, C and W share identical prompts, and B and D share identical retrieval. The evaluator logs prompt hashes, retrieved record IDs, adapter identity, generated outputs, a constrained option score, and latency separately from adapter activation.

FP16 is used throughout this comparison so all arms share a precision setting. The T4 run has enough memory for the short-sequence rank-4 experiment. This repository does not report a 4-bit benchmark.

## Generate adapters and replay updates

The [generated-adapter notebook](notebooks/03_colab_generated_adapters.ipynb) runs the generator and temporal replay on the saved LoRA run. The [architecture notes](docs/architecture.md) describe the representation, objectives, and publication policies.

```sh
python -m personalization.meta_experiment train --method imitation --adapters runs/sft-v1 --checkpoint runs/imitation
python -m personalization.meta_experiment evaluate --checkpoint runs/imitation --output runs/imitation.json
python -m personalization.meta_experiment train --method behavior --checkpoint runs/behavior
python -m personalization.meta_experiment evaluate --checkpoint runs/behavior --output runs/behavior.json
python -m personalization.continual --generator runs/behavior --output-dir runs/temporal
```

Use `--pool attention` in both generator commands for the attention variant. Use `python -m personalization.memory_store runs/temporal/external-memory` to inspect the copied replay records. The optional `--delete-record ID` removes an individual record from that external store. Saved adapters are independent of the store.

The attention comparison limits evaluation to choice tasks using `--tasks project-choice forecast museum water textile battery`. Generator evaluation persists each generated factor set under the result stem's `generated/USER_ID` directory. The follow-up measurements used `OMP_NUM_THREADS=1`.

Generate a paired report with:

```sh
python -m personalization.analysis runs/sft-v1-test.json runs/report.md \
  --verify-full data/synthetic-v1.json \
  --comparison Imitation runs/imitation.json --comparison Behavior runs/behavior.json \
  --temporal runs/temporal/timeline.json
```

The pairwise preference comparison uses a separate run directory while preserving the held-out users and prompts:

```sh
python -m personalization.train --config configs/lora-preference.json \
  --users user-02 user-05 --output-dir runs/preference
python -m personalization.experiment --split test --arms C --users user-02 user-05 \
  --adapters runs/preference --output runs/preference-test.json
```
