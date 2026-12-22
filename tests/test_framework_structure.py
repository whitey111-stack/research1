"""Structural and static verification tests for digital_twin_privacy.py."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_PATH = REPO_ROOT / "digital_twin_privacy.py"
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"


class DigitalTwinFrameworkStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = MODULE_PATH.read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.source, filename=str(MODULE_PATH))

    def test_framework_class_and_required_pipeline_methods_exist(self) -> None:
        classes = {
            node.name: node
            for node in self.tree.body
            if isinstance(node, ast.ClassDef)
        }
        self.assertIn("DigitalTwinFramework", classes)

        methods = {
            node.name
            for node in classes["DigitalTwinFramework"].body
            if isinstance(node, ast.FunctionDef)
        }
        expected_methods = {
            "__init__",
            "download_datasets",
            "_generate_simulated_data",
            "preprocess_datasets",
            "implement_differential_privacy",
            "implement_federated_learning",
            "implement_secure_multiparty_computation",
            "evaluate_privacy_protection",
            "evaluate_data_utility",
            "evaluate_computational_performance",
            "run_attack_resistance_testing",
            "generate_visualizations",
            "generate_report",
            "run_full_evaluation",
        }
        missing = expected_methods - methods
        self.assertEqual(missing, set(), msg=f"Missing methods: {sorted(missing)}")

    def test_cli_entrypoint_exists(self) -> None:
        top_level_funcs = {
            node.name
            for node in self.tree.body
            if isinstance(node, ast.FunctionDef)
        }
        self.assertIn("main", top_level_funcs)

    def test_requirements_cover_core_privacy_stack(self) -> None:
        req_lines = [
            line.strip().lower()
            for line in REQUIREMENTS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        for pkg in ("numpy", "pandas", "scikit-learn", "tensorflow", "tensorflow-privacy", "cryptography"):
            self.assertTrue(
                any(line.startswith(pkg) for line in req_lines),
                msg=f"Expected `{pkg}` in requirements.txt",
            )


if __name__ == "__main__":
    unittest.main()
