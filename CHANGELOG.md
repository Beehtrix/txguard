# Changelog

All notable changes to this project will be documented here. The format is
based on Keep a Changelog and the project uses semantic versioning.

## [Unreleased]

### Added

- `examples/numpy_adapter.py`: a PyTorch-free example that wraps a NumPy model in a
  `state_dict()` / `load_state_dict()` adapter and runs one accept and one reject.
- CI job that installs NumPy (without PyTorch) so the NumPy tests and example are not skipped.

## [0.2.1] - 2026-12-01

### Fixed

- `state_equal()` no longer raises on sparse tensors; sparse and quantised
  tensors are densified/dequantised before comparison, and the fallback for
  tensors that cannot be byte-viewed treats NaN positions as equal so the
  primary and fallback semantics agree.

### Added

- A warning is emitted when a module-like target is transacted without
  `optimizer=`, so the snapshot scope is not silently narrower than expected.

### Docs

- Clarified `accepted` (learnability/retention decision; failed rollback
  vetoes; unchecked rollback is not claimed verified).
- Added guidance against using vocabulary size as `k_classes` for LLM gates.

## [0.2.0] - 2026-12-01

### Changed (breaking)

- `GateReport.rollback` is now tri-state (`None` = unchecked) and never
  defaults to `True`; verification is only recorded when supplied. A failed
  rollback vetoes `accepted`; unchecked rollback is not claimed as verified.
  Attach a verified result with `GateReport.with_rollback()`.
- `GateReport.to_dict()` / `from_dict()` added; `accepted` is included (fixes
  the silent omission from `dataclasses.asdict()`).
- `retention_ok()` now fails when a baseline capability is missing from the
  updated scores, even if its baseline score is 0.0.
- `state_equal()` is now bit-exact: IEEE-754 float comparison (signed zero and
  NaN), byte-level tensor comparison, and NumPy array/scalar support.

### Added

- `UpdateTransaction(..., optimizer=..., scheduler=...)`: optimizer and
  scheduler state are snapshotted and restored with the model.
- Context-manager support (`with UpdateTransaction(...)`) with automatic
  rollback on exceptions or on an uncommitted exit.
- `abort()`, `snapshot_scope`, `last_report`, `last_rollback_verified`.
- Tests for fail-closed reporting, optimizer rollback, NaN/signed-zero,
  context-manager cleanup, NumPy arrays, and serialization.
- `docs/real_model_validation.md` + `scripts/real_model_check.py`: real
  pretrained-model validation (Qwen2.5-0.5B, CPU) covering accepted and
  rejected updates with verified optimizer-aware rollback.

## [0.1.1] - 2026-12-01

### Changed

- Relicensed from AGPL-3.0-only to Apache-2.0 to make it easier for individual
  and corporate contributors to adopt and contribute.
- Added a Transformer rollback test and adapter-module transaction test (30 tests).
- Added docs/transformers.md with scaling and distributed caveats.

## [0.1.0] - 2026-12-01

### Added

- `UpdateTransaction` with `begin`, `evaluate`, `commit`, `reject`.
- Dependency-free gates: chance-relative learnability and per-capability
  retention.
- Immutable `GateReport` with `accepted` property.
- Bit-exact rollback verification for PyTorch modules and plain state
  dictionaries.
- Test suite (stdlib `unittest`) and CI workflow.
