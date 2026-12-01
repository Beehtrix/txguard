# Using TxGuard with Transformers and large models

## PyTorch, not Transformer-specific

Transformer is an **architecture** (attention-based sequence model). PyTorch is a
**framework** that implements that architecture. TxGuard sits one level above
both: it works with any object that exposes `state_dict()` / `load_state_dict()`.
That includes `torch.nn.TransformerEncoder`, Hugging Face `transformers` models,
`timm` image models, and custom `nn.Module` subclasses. The library does not
read model code or assume an architecture.

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("some/model")  # a torch.nn.Module
tx = UpdateTransaction(model)
```

## Two operating modes

### 1. Adapter / PEFT updates (recommended for large models)

Wrap **only the trainable adapter module**, not the base model. The snapshot
cost becomes the adapter size instead of the full model:

```python
# e.g. a LoRA-like adapter module attached to each block
tx = UpdateTransaction(adapter_module)   # snapshot = adapter parameters only
tx.begin()
train_adapter_on_new_task()              # only adapter weights change
report = tx.evaluate(selected_accuracy=..., k_classes=...,
                     baseline_scores=old_scores, updated_scores=new_scores)
if report.accepted:
    tx.commit()
# otherwise: tx.reject() restores the adapter bit-exactly
```

Typical adapter sizes are megabytes or fewer, so snapshots are cheap and
rollback is fast. The base model never enters the transaction.

### 2. Full fine-tune updates

`begin()` deep-copies the full `state_dict()`. That is fine for small and
medium models, but large models do not fit comfortably in memory alongside the
optimizer and activations. Approximate snapshot costs (weights only):

| Model | bf16 snapshot | fp32 snapshot |
| --- | --- | --- |
| 1B params | 2 GB | 4 GB |
| 7B params | 14 GB | 28 GB |
| 13B params | 26 GB | 52 GB |
| 70B params | 140 GB | 280 GB |

For full fine-tunes, pass `optimizer=` and/or `scheduler=` so their state is
rolled back with the weights. A restored model with stale optimizer moments
can keep learning very slowly even though the parameters look correct:

```python
tx = UpdateTransaction(model, optimizer=optimizer, scheduler=scheduler)
```

For models beyond a few billion parameters, prefer the adapter pattern, or
store the snapshot on disk yourself and use `UpdateTransaction` around a loaded
copy only if memory allows.

## Determinism checklist

- Call `model.eval()` before comparing outputs: dropout and batch-norm make
  forward passes stochastic in training mode.
- Compare weights with `state_equal` (byte-level for tensors) and outputs with
  fixed input seeds.
- Pin the model revision and tokenizer version in your own logs.

## Scale and distributed caveats

- **DDP**: each rank can open a transaction on its local model, but only rank 0
  should record the decision; keep the snapshot per-rank.
- **FSDP / sharded checkpoints**: `state_dict()` may return sharded tensors or
  require `FullStateDictConfig`; verify the format before relying on bit-exact
  restore across ranks.
- **Quantised models**: `state_dict()` may contain packed/quantised tensors;
  snapshot and restore still work as opaque values, but adapter merging and
  serialisation rules are model-specific.
- **Tied weights** (e.g. embeddings): a plain state dict may contain the same
  tensor under several keys, doubling snapshot size.

## Gate scores for language models

TxGuard does not dictate how accuracy is measured. Pass any held-out metric
expressed in [0, 1]: exact-match rate, pass@1, multiple-choice accuracy, or a
calibrated success rate. The learnability gate only needs a chance level
(`k_classes`) that is meaningful for your metric.

If your metric is not bounded in [0, 1], normalise it before calling
`evaluate()`, or call the gate functions directly with your own scale.

## What is deliberately out of scope

- No distributed coordination or locking across nodes.
- No model download, tokenizer handling, or training loop.
- No automatic decisions about which updates should be attempted.
