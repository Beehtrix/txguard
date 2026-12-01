# Design notes

## Problem statement

Model updates are usually applied with a single operation and no explicit
acceptance step. If the update is bad, the previous state is gone. TxGuard
makes the update a transaction with explicit accept/reject decisions.

## Transaction semantics

1. `begin()` deep-copies `target.state_dict()`. The snapshot is independent of
   later in-place mutations.
2. The caller applies the candidate update to the model.
3. `evaluate()` builds an immutable report from caller-supplied scores:
   - learnability: does the selected accuracy clear the chance-relative
     threshold?
   - retention: does every baseline capability keep at least the configured
     fraction of its previous score?
   - rollback: did the caller verify restoration (or is it assumed for a
     still-open transaction)?
4. `commit()` drops the snapshot. `reject()` restores it, verifies bit-exact
   equality, and ends the transaction.

## Gate semantics

For `k` classes the default threshold is:

```
threshold = 1/k + margin * (1 - 1/k)
```

where `margin` defaults to 0.30. This keeps the bar proportional to the
difficulty of the label space: a binary problem requires 0.65, a 4-class
problem requires 0.475. Retention defaults to 0.90 of each baseline score.

## Guarantees

- The snapshot is a deep copy. Mutating the model does not mutate the
  snapshot.
- `reject()` returns whether the restored state is bit-exactly equal to the
  snapshot.
- Reports are immutable and include the threshold that was applied.

## Non-guarantees and limits

- Accuracy scores are caller-supplied. Garbage in, garbage out: the library
  cannot detect dishonest evaluation.
- The transaction is single-process and non-reentrant.
- Snapshot size is the full state dict; very large models may want external
  storage instead.
- No automatic scheduling of when updates should happen.
