# Changelog

All notable changes to this project will be documented here. The format is
based on Keep a Changelog and the project uses semantic versioning.

## [0.1.0] - 2026-12-01

### Added

- `UpdateTransaction` with `begin`, `evaluate`, `commit`, `reject`.
- Dependency-free gates: chance-relative learnability and per-capability
  retention.
- Immutable `GateReport` with `accepted` property.
- Bit-exact rollback verification for PyTorch modules and plain state
  dictionaries.
- Test suite (stdlib `unittest`) and CI workflow.
