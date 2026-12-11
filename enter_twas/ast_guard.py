"""AST guard preventing silent NaN->0 / fillna(0) / MissingSentinel->0 coercions across enter_twas."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List


FORBIDDEN_CALLS = {
    "nan_to_num",
    "fillna",
}


def scan_file_for_silent_coercions(path: Path) -> List[Dict[str, object]]:
    """Scan a single Python source file for forbidden silent zero-imputation patterns."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    violations: List[Dict[str, object]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                func_name = node.func.id

            if func_name == "nan_to_num":
                violations.append({
                    "file": path.name,
                    "line": (node.lineno if hasattr(node, "lineno") else -1),
                    "rule": "NO_NAN_TO_NUM",
                    "detail": "np.nan_to_num silently coerces NaN to 0.0; use MissingSentinel.",
                })
            elif func_name == "fillna":
                # Flag fillna(0) or fillna(0.0)
                if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value in (0, 0.0):
                    violations.append({
                        "file": path.name,
                        "line": (node.lineno if hasattr(node, "lineno") else -1),
                        "rule": "NO_FILLNA_ZERO",
                        "detail": "fillna(0) silently coerces missing values to 0.0.",
                    })
        # Flag inline ternary: `0.0 if is_missing(x) else ...`
        if isinstance(node, ast.IfExp):
            test = node.test
            if isinstance(test, ast.Call):
                fn = test.func.id if isinstance(test.func, ast.Name) else (
                    test.func.attr if isinstance(test.func, ast.Attribute) else ""
                )
                if fn == "is_missing" and isinstance(node.body, ast.Constant) and node.body.value in (0, 0.0):
                    violations.append({
                        "file": path.name,
                        "line": (node.lineno if hasattr(node, "lineno") else -1),
                        "rule": "NO_MISSING_TO_ZERO_TERNARY",
                        "detail": "Ternary `0.0 if is_missing(...)` coerces MissingSentinel to 0.0.",
                    })
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            for val in node.values[1:]:
                if (
                    isinstance(val, ast.Constant)
                    and isinstance(val.value, (int, float))
                    and not isinstance(val.value, bool)
                    and val.value == 0
                ):
                    violations.append(
                        {
                            "file": str(path),
                            "line": (node.lineno if hasattr(node, "lineno") else -1),
                            "rule": "OR_ZERO_FALLBACK",
                            "detail": "Forbidden `x or 0` silent zero fallback.",
                        }
                    )
    return violations


def audit_package_ast(package_dir: Path) -> List[Dict[str, object]]:
    """Scan a single Python file or recursively scan a directory for silent coercions."""
    violations: List[Dict[str, object]] = []
    target = Path(package_dir)
    if target.is_file():
        if target.suffix == ".py" and target.name != "ast_guard.py":
            violations.extend(scan_file_for_silent_coercions(target))
        return violations
    for py_file in sorted(target.rglob("*.py")):
        if py_file.name == "ast_guard.py":
            continue
        violations.extend(scan_file_for_silent_coercions(py_file))
    return violations
