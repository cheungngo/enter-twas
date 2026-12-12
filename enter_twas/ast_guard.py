"""AST guard preventing silent NaN->0 / fillna(0) / MissingSentinel->0 coercions and BAR_INCREMENT mutation (v1.5.0)."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

FORBIDDEN_CALLS = {
    "nan_to_num",
    "fillna",
}

_ALLOW_RE = re.compile(r"#\s*enter:\s*allow-zero-fill\s+reason=\S+", re.IGNORECASE)


def _has_allow_comment(lines: List[str], node: ast.AST) -> bool:
    start = getattr(node, "lineno", 1)
    end = getattr(node, "end_lineno", start) or start
    for ln in range(max(1, start), min(len(lines), end) + 1):
        if _ALLOW_RE.search(lines[ln - 1]):
            return True
    return False


def _is_zero_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value) == 0.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_zero_literal(node.operand)
    return False


def _targets_bar_increment(node: ast.AST) -> bool:
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and n.id == "BAR_INCREMENT":
            return True
        if isinstance(n, ast.Attribute) and n.attr == "BAR_INCREMENT":
            return True
    return False


def _scan_source(source: str, file_label: str, path_str: str, cell_index: Optional[int] = None) -> List[Dict[str, object]]:
    lines = source.splitlines()
    tree = ast.parse(source, filename=path_str)
    violations: List[Dict[str, object]] = []

    for node in ast.walk(tree):
        lineno = node.lineno if hasattr(node, "lineno") else -1

        # BAR_INCREMENT mutation guard (never allowlisted)
        if isinstance(node, ast.AugAssign) and _targets_bar_increment(node.target):
            violations.append({
                "file": file_label,
                "line": lineno,
                "rule": "BANNED_BAR_INCREMENT_MUTATION",
                "detail": "Augmented assignment to BAR_INCREMENT forbidden (BAR_INCREMENT = 0).",
            })
        elif isinstance(node, ast.Assign):
            if any(_targets_bar_increment(t) for t in node.targets) and not _is_zero_literal(node.value):
                violations.append({
                    "file": file_label,
                    "line": lineno,
                    "rule": "BANNED_BAR_INCREMENT_MUTATION",
                    "detail": "BAR_INCREMENT must remain locked at 0.",
                })
        elif isinstance(node, ast.AnnAssign) and _targets_bar_increment(node.target):
            if node.value is not None and not _is_zero_literal(node.value):
                violations.append({
                    "file": file_label,
                    "line": lineno,
                    "rule": "BANNED_BAR_INCREMENT_MUTATION",
                    "detail": "Annotated assignment to BAR_INCREMENT != 0 forbidden.",
                })

        if isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                func_name = node.func.id

            if func_name == "setattr" and len(node.args) >= 2:
                if isinstance(node.args[1], ast.Constant) and node.args[1].value == "BAR_INCREMENT":
                    violations.append({
                        "file": file_label,
                        "line": lineno,
                        "rule": "BANNED_BAR_INCREMENT_MUTATION",
                        "detail": "setattr on BAR_INCREMENT forbidden.",
                    })
            elif func_name == "nan_to_num" and not _has_allow_comment(lines, node):
                violations.append({
                    "file": file_label,
                    "line": lineno,
                    "rule": "NO_NAN_TO_NUM",
                    "detail": "np.nan_to_num silently coerces NaN to 0.0; use MissingSentinel.",
                })
            elif func_name == "fillna" and not _has_allow_comment(lines, node):
                if node.args and _is_zero_literal(node.args[0]):
                    violations.append({
                        "file": file_label,
                        "line": lineno,
                        "rule": "NO_FILLNA_ZERO",
                        "detail": "fillna(0) silently coerces missing values to 0.0.",
                    })

        if isinstance(node, ast.IfExp) and not _has_allow_comment(lines, node):
            test = node.test
            if isinstance(test, ast.Call):
                fn = test.func.id if isinstance(test.func, ast.Name) else (
                    test.func.attr if isinstance(test.func, ast.Attribute) else ""
                )
                if fn == "is_missing" and _is_zero_literal(node.body):
                    violations.append({
                        "file": file_label,
                        "line": lineno,
                        "rule": "NO_MISSING_TO_ZERO_TERNARY",
                        "detail": "Ternary `0.0 if is_missing(...)` coerces MissingSentinel to 0.0.",
                    })

        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or) and not _has_allow_comment(lines, node):
            for val in node.values[1:]:
                if _is_zero_literal(val):
                    violations.append({
                        "file": path_str,
                        "line": lineno,
                        "rule": "OR_ZERO_FALLBACK",
                        "detail": "Forbidden `x or 0` silent zero fallback.",
                    })

    if cell_index is not None:
        for v in violations:
            v["cell_index"] = cell_index
    return violations


def _strip_notebook_magics(cell_source: str) -> str:
    raw_lines = cell_source.splitlines()
    if raw_lines and raw_lines[0].lstrip().startswith("%%"):
        return f"# cell magic skipped: {raw_lines[0].lstrip()}"
    return "\n".join(
        f"# magic stripped: {ln.lstrip()}" if ln.lstrip().startswith(("%", "!")) else ln
        for ln in raw_lines
    )


def scan_file_for_silent_coercions(path: Path) -> List[Dict[str, object]]:
    """Scan a single Python (.py) or Jupyter notebook (.ipynb) file for forbidden patterns."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".ipynb":
        nb = json.loads(text)
        viols: List[Dict[str, object]] = []
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") == "code":
                src = cell.get("source", "")
                if isinstance(src, list):
                    src = "".join(src)
                viols.extend(_scan_source(_strip_notebook_magics(src), p.name, str(p), cell_index=idx))
        return viols
    return _scan_source(text, p.name, str(p))


def audit_package_ast(package_dir: Path) -> List[Dict[str, object]]:
    """Scan a single Python/notebook file or recursively scan a directory for silent coercions."""
    violations: List[Dict[str, object]] = []
    target = Path(package_dir)
    if target.is_file():
        if target.suffix in (".py", ".ipynb") and target.name != "ast_guard.py":
            violations.extend(scan_file_for_silent_coercions(target))
        return violations
    for py_file in sorted(target.rglob("*.py")):
        if py_file.name == "ast_guard.py":
            continue
        violations.extend(scan_file_for_silent_coercions(py_file))
    return violations
