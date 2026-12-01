# Design notes

## Problem statement

Model updates are usually applied with a single operation and no explicit
acceptance step. If the update is bad, the previous state is gone. TxGuard
makes the update a transaction with explicit accept/reject decisions.

## Transaction semantics

1. `begin()` deep-copies the model `state_dict()` and, when configured, the
   `optimizer.state_dict()` and `scheduler.state_dict()`. Snapshots are
   independent of later in-place mutations.
2. The caller applies the candidate update.
3. `evaluate()` builds an immutable report from caller-supplied scores:
   - learnability: does the selected accuracy clear the chance-relative
     threshold?
   - retention: does every baseline capability keep at least the configured
     fraction of its previous score, and is each capability still measured?
   - rollback: tri-state. `None` until verified, then `True`/`False`.
4. `commit()` drops the snapshot. `reject()` restores all in-scope state and
   verifies bit-exact equality (`last_rollback_verified`).

Exiting a `with UpdateTransaction(...)` block without `commit()` rolls back
automatically; exceptions are re-raised after the rollback attempt.

## Gate semantics

For `k` classes the default threshold is:

~~~
threshold = 1/k + margin * (1 - 1/k)
~~~

where `margin` defaults to 0.30. This keeps the bar proportional to the
difficulty of the label space: a binary problem requires 0.65, a 4-class
problem requires 0.475. Retention defaults to 0.90 of each baseline score.

## Fail-closed rules

- `rollback` starts as `None` and never defaults to `True`; verification is
  only recorded when supplied with `with_rollback(...)` / `rollback_ok=`.
- `accepted` is the learnability/retention decision; a failed rollback
  verification (`rollback=False`) vetoes acceptance.
- A baseline capability that is missing from `updated_scores` fails retention,
  even when its baseline score is 0.0.
- Exiting a context-managed transaction without `commit()` rolls back.

## Exactness

`state_equal` compares bit patterns, not just values:

- floats use IEEE-754 bytes, so `0.0 != -0.0` and identical NaN bit patterns
  compare equal;
- PyTorch tensors are compared byte-for-byte on CPU (NaN and signed zero
  included), with a value-comparison fallback for tensors that cannot be
  viewed as bytes;
- NumPy arrays/scalars are compared by dtype, shape, and bytes;
- mappings and sequences are compared recursively;
- sparse and quantised tensors are densified / dequantised before comparison;
- if a tensor still cannot be byte-viewed, a value comparison is used that
  treats NaN positions as equal, so the fallback agrees with the primary NaN
  semantics instead of contradicting it.

Limits: the fallback cannot recover bit information that the tensor type hides;
exotic subclasses should be checked explicitly if exact bit semantics are
required.

## Scope (important)

The transaction covers the model `state_dict()` (parameters and buffers) plus
optional optimizer/scheduler state dicts. It does **not** cover:

- RNG state, dataloaders, gradient accumulators, or other training state;
- distributed/sharded checkpoints (`FSDP` sharded state dicts need special
  handling);
- device placement or memory offload (the snapshot stays on the original
  device).

A verified rollback restores the snapshot; it does not guarantee the model is
in a good position to keep training. In particular, if optimizer state is not
included, stale moments can severely slow subsequent learning.

## Non-guarantees and limits

- Accuracy scores are caller-supplied. Garbage in, garbage out: the library
  cannot detect dishonest evaluation.
- The transaction is single-process and non-reentrant.
- Snapshot size is the full state dict; very large models may want external
  storage instead.
- No automatic scheduling of when updates should happen.
