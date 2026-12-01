# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 TxGuard contributors
"""Keep the test-running instructions in CONTRIBUTING.md accurate."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTRIBUTING = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")


class ContributingTestDocsTests(unittest.TestCase):
    def test_documented_test_files_exist(self):
        for name in ("test_torch_integration.py", "test_numpy_integration.py"):
            self.assertIn(name, CONTRIBUTING)
            self.assertTrue((ROOT / "tests" / name).is_file(), name)

    def test_documented_torch_only_command_matches_ci(self):
        command = 'python -m unittest discover -s tests -p "test_torch_integration.py"'
        self.assertIn(command, CONTRIBUTING)
        ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn(command, ci)

    def test_torch_tests_are_guarded_by_skip(self):
        source = (ROOT / "tests" / "test_torch_integration.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('skipIf(torch is None, "PyTorch is not installed")', source)


if __name__ == "__main__":
    unittest.main()
