"""Checks that every baseline compiler is installed. Run with: uv run python -m unittest discover tests"""
import importlib
import os
import subprocess
import sys
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

# Each runner imports its compiler at module level, so importing the runner checks the installation.
RUNNERS = {
    "ZAC": "baselines.zac_runner",
    "PachinQo": "baselines.pachinqo_runner",
    "PowerMove": "baselines.powermove_runner",
    "QMAP": "baselines.qmap_runner",
    "ZAP": "baselines.zap_runner",
    "MultiQ": "baselines.multiq_runner",
}


class BaselineImportTest(unittest.TestCase):
    def test_runners_import(self):
        for name, module in RUNNERS.items():
            with self.subTest(compiler=name):
                importlib.import_module(module)

    def test_atomique_environment(self):
        from baselines.atomique_runner import ATOMIQUE_VENV_PYTHON

        if not os.path.isfile(ATOMIQUE_VENV_PYTHON):
            self.skipTest("Atomique environment not installed (only needed for Figure 1), see README")
        # The driver is imported the same way the runner calls it, from the repository root.
        result = subprocess.run(
            [ATOMIQUE_VENV_PYTHON, "-c", "import compilers.atomique.driver"],
            cwd=REPO_ROOT, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
