# Contributing to TxGuard

Thanks for helping. This project intentionally keeps a very small surface, so
the best contributions are focused and well-tested.

## Ground rules

- Be civil. See `CODE_OF_CONDUCT.md`.
- Only submit code you have the right to license.
- All contributions are licensed under **Apache-2.0**. By opening a pull
  request you agree to license your contribution under the same terms
  (including the patent grant in section 3 of the licence).
- Every commit must be signed off under the Developer Certificate of Origin
  (`git commit -s`). See `DCO.txt`.
- Do not add dependency-heavy code to the core package; keep it stdlib-only.

## Development setup

~~~bash
git clone https://github.com/Hiewu/txguard.git
cd txguard
python -m venv .venv
. .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,torch]"
python -m unittest discover -s tests -v
~~~

The test suite is stdlib `unittest`, so it also runs with:

~~~bash
python -m unittest discover -s tests -v
~~~

PyTorch tests are skipped automatically when PyTorch is not installed.

## Pull request checklist

- [ ] Tests added or updated for behaviour changes.
- [ ] `python -m unittest discover -s tests` passes locally.
- [ ] Public API changes are reflected in `README.md` and `docs/`.
- [ ] No secrets, credentials, private paths, or personal data in the diff.
- [ ] Commit messages are signed off (`Signed-off-by:`).
- [ ] Change is documented in `CHANGELOG.md` when user-visible.

## Scope

Out of scope for this repository:

- training loops or model architectures;
- dataset acquisition or benchmark leaderboards;
- automatic decision-making about when to update a model.

In scope: transaction lifecycle, gate semantics, framework adapters,
determinism, reporting, and documentation.

## Review

Maintainers review for correctness, API surface, tests, and licence fit.
Small PRs are merged faster. If you want to work on something large, open an
issue first.
