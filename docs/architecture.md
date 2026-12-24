# Experimental architecture

The frozen checkpoint is shared across conditions. Baseline and retrieval evaluate an unwrapped checkpoint. The gradient-trained arms use one saved LoRA per user; the hybrid arm adds the exact retrieval context used by retrieval alone. Every query has a prompt hash and a record of which memory and adapter it used.

```text
dated interactions
  ├─ audited episodic and semantic evidence ── lexical retrieval ──┐
  ├─ historical supervision ─── independently stored LoRA ────────┤
  └─ scoped record encoding ─── context-to-LoRA generator ─────────┤
                                                                  ▼
                                                    frozen checkpoint
                                                                  │
                                               held-out paired evaluation
```

## Context and generated adapters

The encoder embeds each record separately with signed feature hashing over words and adjacent word pairs. It groups vectors into stable, recent, episodic, and uncertainty scopes and includes confidence and direct-observation features. Each scope pools records by weighted mean or by learned attention with a confidence prior. This deterministic embedding avoids a second model and makes this prototype insensitive to encoder API drift. Its lexical features may conflate word senses, and scope pooling discards some order.

A transformer over dated records could preserve relationships across events and scopes at higher training and inference cost. A learned table of user embeddings would offer a compact comparator for known users. A new user would need an embedding inferred from history or optimized separately, which changes the held-out user test. The current scoped encoder gives both pooling methods the same record information.

The controller receives four pooled vectors and emits coefficients for layer-specific banks of LoRA factors. Each generated adapter has the configured rank and applies the effective update `(alpha / rank) * B @ A` to attention projections. The layer bank reduces generator size compared with producing every factor element from an unconstrained dense output. Its learned subspace can limit generalization to very different users.

The imitation objective measures differences between effective updates with low-rank Gram matrix products. Two factorizations that induce the same update can have zero imitation loss. The behavioral objective injects differentiable generated factors into the frozen model and uses completion loss on later examples from meta-training users. Both are evaluated through generated answers on the same meta-test users, whose independent adapters and evaluation labels are outside generator training. A generated adapter is computed once from historical records and used without retrieving them at inference.

The experiment compares conditional generators on six authored profiles. The shuffled user holdout tests transfer across these profiles. It does not establish transfer across real people, schemas, or populations. Larger studies should vary history length, introduce users with differently expressed and interacting preferences, and account for user-level dependence.

## Time, versioning, and deletion

The replay derives each history as of a date and only applies the outdated status after there is evidence of a change. It compares publication after every observation, after a fixed count, after a confirmed change, and by generation from accumulated context. Gradient-based variants use fresh training from each published snapshot. They share versions when their snapshot dates match. This measures when to publish and the effect of retaining an older adapter. It gives no evidence about online warm-start training or a general drift detector.

The external store exposes individual records for inspection and deletion. Saved adapters are separate artifacts. The replay deletes a copied record, inspects what retrieval can now see, and checks the saved parameter digest and parametric response. Validating unlearning would require a stronger deletion baseline and downstream tests against information that was previously encoded.

## Foundations

- Hu et al. derive low-rank frozen-model adaptation in [LoRA](https://arxiv.org/abs/2106.09685).
- Ha, Dai, and Le study networks that produce parameter values for other networks in [HyperNetworks](https://arxiv.org/abs/1609.09106).
