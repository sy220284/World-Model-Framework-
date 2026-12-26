"""Acceptance checks for the standalone, standard-library research package."""

import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]
PACKAGE = "ywm_research"


def invalid_imports(path, source):
    """List static import statements that escape the independent package."""
    result = []
    # e.g. package/module.py allows level 1; package/sub/module.py allows 2.
    package_depth = len(path.parts) - 1

    def check(name, lineno):
        root = name.split(".")[0]
        if root != PACKAGE and root not in sys.stdlib_module_names:
            result.append(f"{path}:{lineno}: {name}")

    for node in ast.walk(ast.parse(source, filename=str(path))):
        if isinstance(node, ast.Import):
            for target in node.names:
                check(target.name, node.lineno)
        elif isinstance(node, ast.ImportFrom):
            if node.level > package_depth:
                result.append(f"{path}:{node.lineno}: relative import escapes package")
            elif not node.level and node.module:
                check(node.module, node.lineno)
        elif isinstance(node, ast.Call):
            function = node.func
            dynamic = (
                isinstance(function, ast.Name)
                and function.id in {"__import__", "import_module"}
                or isinstance(function, ast.Attribute)
                and function.attr in {"__import__", "import_module"}
            )
            if dynamic:
                # The independent package intentionally has no plugin-loading
                # or dynamic import interface. This guards ordinary dynamic
                # import calls even if their branches are not run by the demo.
                result.append(f"{path}:{node.lineno}: dynamic import")
    return result


class ResearchIsolationTests(unittest.TestCase):
    def test_static_guard_rejects_legacy_and_external_imports(self):
        path = Path(PACKAGE, "example.py")
        source = (
            "from . import observations\n"
            "from ywm_research import store\n"
            "import json\n"
            "from ywm import old\n"
            "import ywm_legacy as other\n"
            "import unavailable_external_library\n"
            "from .. import outside\n"
            "importlib.import_module('ywm_legacy')\n"
        )
        violations = invalid_imports(path, source)
        self.assertEqual(len(violations), 5)
        for target in (
            "ywm", "ywm_legacy", "unavailable_external_library",
            "escapes package", "dynamic import",
        ):
            self.assertTrue(any(target in row for row in violations), violations)

    def test_all_production_modules_stay_inside_research_and_stdlib(self):
        modules = sorted((REPO / PACKAGE).rglob("*.py"))
        self.assertTrue(modules, "the standalone research package is missing")
        self.assertTrue((REPO / PACKAGE / "__init__.py").is_file())
        symlinks = [p for p in (REPO / PACKAGE).rglob("*") if p.is_symlink()]
        self.assertEqual(symlinks, [], "the isolated package must not link to external files")
        violations = [
            issue
            for path in modules
            for issue in invalid_imports(
                path.relative_to(REPO), path.read_text(encoding="utf-8")
            )
        ]
        self.assertEqual(violations, [], "\n".join(violations))

    def test_cli_runs_with_only_research_package_and_stdlib(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(
                REPO / PACKAGE,
                root / PACKAGE,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            database = root / "inventory.sqlite3"

            def call(*args):
                proc = subprocess.run(
                    [sys.executable, "-E", "-S", "-B", "-m", PACKAGE, *args],
                    cwd=root,
                    env={**os.environ, "PYTHONUTF8": "1"},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    encoding="utf-8",
                    timeout=60,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                return proc.stdout

            self.assertIn("demo", call("--help"))
            demo = json.loads(call("demo", "--store", str(database)))
            self.assertEqual(demo["domain"], "inventory")
            self.assertTrue(demo["published"])
            self.assertTrue(demo["retention"]["passed"])
            self.assertTrue(database.is_file(), "demo should persist inventory evidence")
            status = json.loads(call("status", "--store", str(database)))
            self.assertIn(demo["capability_id"], status["active_ids"])


if __name__ == "__main__":
    unittest.main()
