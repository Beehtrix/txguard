# Changelog

All notable changes to this project will be documented here. The format is
based on Keep a Changelog and the project uses semantic versioning.

## [Unreleased]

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
