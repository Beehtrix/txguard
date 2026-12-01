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

### Running the tests with and without PyTorch

The test suite is stdlib `unittest`; PyTorch is optional. The tests in
`tests/test_torch_integration.py` are skipped automatically when PyTorch is not
installed, so you can run the suite either way.

Without PyTorch (core install only, `pip install -e .`):

~~~bash
python -m unittest discover -s tests
~~~

~~~text
........................sssssssssssssss........................
----------------------------------------------------------------------
Ran 63 tests in 0.006s

OK (skipped=15)
~~~

Here 12 of the skips are `tests/test_torch_integration.py` ("PyTorch is not
installed") and 3 are `tests/test_numpy_integration.py` ("NumPy is not
installed"). Add `-v` to see each skipped test and its reason.

With PyTorch (`pip install -e ".[torch]"`):

~~~bash
python -m unittest discover -s tests
~~~

~~~text
Ran 63 tests in 1.543s

OK (skipped=3)
~~~

The torch tests now run; the 3 remaining skips are the NumPy tests, which need
NumPy installed separately. To run only the PyTorch tests:

~~~bash
python -m unittest discover -s tests -p "test_torch_integration.py" -v
~~~

Test counts and timings change as tests are added; what matters is `OK` with no
failures or errors.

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
