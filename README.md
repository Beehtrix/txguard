# TxGuard

**Transactional, gated updates for PyTorch models.**

[![CI](https://github.com/Hiewu/txguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Hiewu/txguard/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Hiewu/txguard?sort=semver)](https://github.com/Hiewu/txguard/releases)
[![License](https://img.shields.io/github/license/Hiewu/txguard)](LICENSE)

Status: **alpha** — the API may change before 1.0. See [CHANGELOG.md](CHANGELOG.md) for the latest release.

---

## Why

When a trained model is updated, three failures are common and expensive:

1. **The new capability is not actually learned** - accuracy ends up near
   chance, but the update is shipped anyway.
2. **Old capabilities regress silently** - overall metrics look fine while
   existing behaviour decays.
3. **The update cannot be undone** - there is no clean way back to the last
   known-good parameters.

TxGuard adds a small acceptance layer around the update step:

```
begin -> apply candidate -> evaluate gates -> commit
                                      \-> reject -> bit-exact restore
```

It does not decide whether an update is *worth* doing. It makes the safety
checks explicit, testable, and recordable.

Requirements: Python 3.10+ (PyTorch optional).

## Features

- `UpdateTransaction`: snapshot, validate, commit, or roll back.
- Bit-exact rollback verification for PyTorch modules (or any object exposing
  `state_dict()` / `load_state_dict()`).
- Dependency-free acceptance gates: chance-relative learnability threshold and
  per-capability retention check.
- Immutable `GateReport` that can be logged or returned by an API.
- PyTorch is optional: the core works with plain dictionaries and lists.
- No global state, no hidden history, no automatic training.

## Install

~~~bash
# from a clone (package is not on PyPI yet)
git clone https://github.com/Hiewu/txguard.git
cd txguard

# core only (no dependencies)
pip install -e .

# with optional PyTorch integration
pip install -e ".[torch]"

# development extras (pytest, ruff)
pip install -e ".[dev]"
~~~

## Quickstart

~~~python
import torch
from torch import nn

from txguard import GateConfig, UpdateTransaction

model = nn.Linear(16, 2)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
config = GateConfig(chance_margin=0.30, retention_ratio=0.90)

# Context manager: an open transaction is rolled back automatically on exit,
# including on exceptions.
with UpdateTransaction(model, config, optimizer=optimizer) as tx:
    # Apply the candidate update to `model` here (train, fine-tune, patch, ...).
    report = tx.evaluate(
        selected_accuracy=0.93,
        k_classes=2,
        baseline_scores={"old-task": 0.90},
        updated_scores={"old-task": 0.89},
    )
    print(report)

    if report.accepted:
        tx.commit()          # accept: keep the update
    # otherwise the block exit restores everything, bit-exactly
~~~

Important: `evaluate()` never measures accuracy itself. You pass in honest
held-out scores; the gates only apply the acceptance rules.

**No false rollback claims.** `report.rollback` is `None` until a verification
result is attached; it never defaults to `True`. `report.accepted` is the
learnability/retention decision, and a failed rollback vetoes it. After calling
`tx.reject()`, attach the result with `report.with_rollback(rollback_ok)` if you
need the verification recorded in the report.

## Scope: what is inside a transaction

In scope by default: the model `state_dict()` (parameters and buffers). Pass
`optimizer=` and/or `scheduler=` to include their `state_dict()` in the
snapshot and rollback; this matters because a parameter rollback that leaves
optimizer moments behind can leave the model unable to keep learning. Out of
scope: RNG state, dataloaders, gradient accumulators, and any training state
not exposed through `state_dict()`.

## Works with Transformer-style models

TxGuard is framework-level, not architecture-specific: it works with any
`torch.nn.Module`. It has been validated end-to-end against a real pretrained
Qwen2.5-0.5B checkpoint (see `docs/real_model_validation.md`). For large
models, wrap only the adapter module so snapshots stay small; see
`docs/transformers.md` for scaling notes and caveats.

## Real-model validation

`docs/real_model_validation.md` records a transaction run on real pretrained
Qwen2.5-0.5B weights: a safe LoRA update was accepted and committed, an
aggressive update that degraded an old capability was rejected, and the
bit-exact rollback restored both the model and optimizer state. It is a manual,
reproducible script (`scripts/real_model_check.py`), not a CI fixture.

## Design principles

- **Fail closed.** Missing scores, dropped capabilities, and failed rollback
  are rejected rather than ignored.
- **Small surface.** Two modules, no hidden magic, no framework lock-in.
- **Explicit inputs.** Accuracy is passed in by the caller; there is no
  silent evaluation on training data.
- **Auditable.** `GateReport` is immutable and reports the threshold that was
  applied.

## Non-goals

- Not a training framework and not an optimiser.
- Does not measure model quality or choose datasets.
- Single-process only; no distributed coordination or locking.
- Does not decide product-level trade-offs (latency, cost, roadmap).

## Contributing

Contributions are welcome. Please read `CONTRIBUTING.md` first. All commits
must be signed off (DCO); contributions are accepted under Apache-2.0,
inbound equals outbound. There is no CLA.

## License

Apache-2.0. See `LICENSE` and `NOTICE`. In short: permissive license;
commercial and closed-source use is allowed. If you redistribute a modified
version, keep the LICENSE/NOTICE attribution. See `GOVERNANCE.md` for the
licensing commitment and trademark policy.

## Security

Please report vulnerabilities privately; see `SECURITY.md`.
