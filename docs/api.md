# API reference

## `txguard.gates`

| Name | Kind | Description |
| --- | --- | --- |
| `GateConfig` | dataclass | `chance_margin` (default 0.30) and `retention_ratio` (default 0.90). |
| `chance_level(k_classes)` | function | Uniform chance level, `1/k`. |
| `learnability_threshold(k_classes, config=None)` | function | Minimum accuracy, `chance + margin * (1 - chance)`. |
| `learnability_ok(accuracy, k_classes, config=None)` | function | Inclusive threshold check. |
| `retention_ok(baseline, updated, config=None)` | function | Per-capability retention check; missing keys count as 0. |
| `GateReport` | dataclass | Immutable `learnability`, `retention`, `rollback`, scores, and `accepted`. |

## `txguard.tx`

| Name | Kind | Description |
| --- | --- | --- |
| `UpdateTransaction(target, config=None)` | class | Transaction around an object with `state_dict` / `load_state_dict`. |
| `UpdateTransaction.begin()` | method | Take a deep snapshot. |
| `UpdateTransaction.evaluate(...)` | method | Build a `GateReport` from caller-supplied scores. |
| `UpdateTransaction.commit()` | method | Keep the update and drop the snapshot. |
| `UpdateTransaction.reject()` | method | Restore, verify bit-exact equality, drop the snapshot. |
| `UpdateTransaction.restore()` | method | Restore and report equality without ending the transaction. |
| `state_equal(left, right)` | function | Structural equality used for verification. |

## Errors

- `TypeError` if a target lacks `state_dict` / `load_state_dict`.
- `ValueError` for invalid class counts or configuration values.
- `RuntimeError` for transactions in the wrong state (e.g. `evaluate()`
  before `begin()`).
