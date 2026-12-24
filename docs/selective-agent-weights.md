# Selective weights for coding agents

This experiment learns a write decision from synthetic coding-agent histories. A repo history contains ownership conventions, a current verification command, a stale command, a temporary workaround, an output artifact path, a workflow preference, and an unconfirmed guess. Later questions ask the agent for the correct repository action. The benchmark scores its proposed answer. It never runs a generated command.

## The learned write

The gate sees text, the relative age of each observation, and whether the author observed or inferred it. It receives no retain or discard labels. It assigns each observation a write score, keeps at most four positive-scoring records, and pools their features to generate rank-4 LoRA factors for a frozen Qwen checkpoint. The gate can select zero records. That yields a zero weight update. Generation uses the resulting factors and the current question. The raw history stays outside the inference prompt.

The forward pass uses a hard mask. During training, a sigmoid surrogate passes gradients through the write scores. Skipped text still takes part in the decision about what to retain. With the chosen mask fixed, skipped text has no path into the generated factors. The write mask limits the number of contributing records. The adapter rank and serialized size are separate.

## Where InfoNCE fits

The primary loss is the model's answer loss on later, no-history coding questions. A soft write penalty discourages keeping every observation. InfoNCE adds a training-only objective. Its query combines the selected history summary with the later task, and its candidate keys represent actions for that task. For example, when `make check` replaces `make smoke`, the current command is positive and the stale command and temporary workaround are negatives. The contrastive branch can see the question and answer candidates during training. The write gate itself only sees the earlier history.

InfoNCE gives the gate a more direct signal about which remembered evidence helps distinguish correct actions. The answer loss checks whether that distinction makes it through the generated weights and into actual model behavior. Task-matched negatives avoid labeling alternatives from another repo as false without specifying the current repo. The objective is inspired by [Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748).

## Evaluation

Four synthetic repositories train the generator. Two held-out repositories test it. All five inference arms answer the same five decisions per held-out repo. The controls are a frozen model, full retrieval, and an adapter generator with permission to use every record. Two learned selectors use the same budget, initialization, and answer supervision, with InfoNCE enabled in one arm. The run records actual selected record IDs, exact answers, input tokens, GPU generation time, request time, and training cost. A decrease in the auxiliary loss alone leaves open whether the agent improved.

The benchmark uses exact commands and paths, workflow choices, and abstention when a guess is unconfirmed. A repo-disjoint split measures transfer to new synthetic repositories. It leaves open whether the method helps on actual patch construction and verification.

## Observed result

The [T4 pilot](../benchmarks/agent-write-t4.md) gives 1/10 correct answers to the frozen model, 3/10 to the all-records adapter, 4/10 to the learned gate, 3/10 to the learned gate with InfoNCE, and 7/10 to retrieval. Both learned variants cut median prompt length from 356.5 to 109 tokens and reduce measured generation time on these ten requests. Their answer scores leave the joint compute, context, and quality target unmet.

The gates produced different write sets. For repo-02, InfoNCE kept the current verification record containing `make check`, while the gate trained only from answer loss and write cost skipped it. Both adapters still proposed the training-set command `tox -e unit` for that repo. Both also kept the throwaway fixture on both held-out repositories. This separates deciding that a record should be written from learning to reproduce the value it contains. The InfoNCE arm lost one matched decision against the learned gate and tied the other nine.

For a coding agent, a stronger supervision signal would come from replaying a workflow with and without an eligible record and measuring whether the action or patch succeeds. Those counterfactual outcomes can supply more informative contrast pairs than text similarity alone. Actual tool success and workflow correctness should remain the acceptance criteria.

## Reproduction

```sh
python -m personalization.agent_write_study --output-dir runs/agent-write-t4
python -m personalization.agent_write_results runs/agent-write-t4/result.json runs/agent-write-t4/report.md
```

Each run writes one independently saved policy per training arm, generated adapter factors for each held-out repo, and a JSON trace. PyTorch and the project's model dependencies are required on a CUDA runtime.
