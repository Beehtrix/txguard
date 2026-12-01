# API reference

## `txguard.gates`

| Name | Kind | Description |
| --- | --- | --- |
| `GateConfig` | dataclass | `chance_margin` (default 0.30) and `retention_ratio` (default 0.90). |
| `chance_level(k_classes)` | function | Uniform chance level, `1/k`. |
| `learnability_threshold(k_classes, config=None)` | function | Minimum accuracy, `chance + margin * (1 - chance)`. |
| `learnability_ok(accuracy, k_classes, config=None)` | function | Inclusive threshold check. |
| `retention_ok(baseline, updated, config=None)` | function | Per-capability retention check; a missing key fails. |
| `GateReport` | dataclass | Immutable report with `learnability`, `retention`, tri-state `rollback`, and derived `accepted`. |

### `GateReport`

| Member | Description |
| --- | --- |
| `rollback` | `None` = unchecked, `True` = verified, `False` = verification failed. |
| `rollback_checked` | Whether a rollback result has been supplied. |
| `precheck_passed` | `learnability and retention` (rollback excluded). |
| `rollback_verified` | True only when `rollback` is `True`. |
| `accepted` | The learnability/retention decision; a failed rollback vetoes it. |
| `with_rollback(verified)` | Returns a copy with the rollback result attached. |
| `to_dict()` / `from_dict(data)` | JSON-friendly round trip, including `accepted`. |

## `txguard.tx`

| Name | Kind | Description |
| --- | --- | --- |
| `UpdateTransaction(target, config=None, *, optimizer=None, scheduler=None)` | class | Transaction around state-dict objects. |
| `begin()` | method | Deep snapshots model + optional optimizer/scheduler state. |
| `evaluate(..., rollback_ok=None)` | method | Build a `GateReport`; `accepted` is the learnability/retention decision, a failed rollback vetoes it, and unchecked rollback is not claimed as verified. |
| `commit()` | method | Keep the update and drop the snapshots. |
| `reject()` | method | Restore all in-scope state, verify bit-exactness, end transaction. |
| `restore()` | method | Restore and report verification without ending the transaction. |
| `abort()` | method | Reject if open; returns False when nothing is open. |
| `snapshot_scope` | property | `["model"]` plus `"optimizer"` / `"scheduler"` when configured. |
| `last_report` | property | Most recent `GateReport`. |
| `last_rollback_verified` | property | Most recent restore verification result. |
| `state_equal(left, right)` | function | Bit-exact structural equality (tensors, NumPy, floats, containers). |

`UpdateTransaction` also works as a context manager:

~~~python
with UpdateTransaction(model, optimizer=optimizer) as tx:
    apply_candidate_update()
    if tx.evaluate(...).accepted:
        tx.commit()
# An open transaction is rolled back here (also on exceptions).
~~~

## Errors

- `TypeError` if a target, optimizer, or scheduler lacks `state_dict` / `load_state_dict`.
- `ValueError` for invalid class counts or configuration values.
- `RuntimeError` for transactions in the wrong state (e.g. `evaluate()`
  before `begin()`).
