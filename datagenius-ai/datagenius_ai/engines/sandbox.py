"""Isolated Python execution sandbox using AST allowlist and bounded subprocess."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from ..core.config import settings

FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "socket", "urllib", "requests", "httpx", "http",
    "shutil", "pathlib", "ctypes", "importlib", "multiprocessing", "threading", "pty",
}
FORBIDDEN_CALLS = {"open", "exec", "eval", "__import__", "compile", "input", "breakpoint"}


def validate_python_ast(code: str) -> None:
    """Reject unsafe imports, filesystem writes, network clients, or dynamic evals."""
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    raise ValueError(f"Security policy blocks import '{alias.name}' in sandbox.")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                raise ValueError(f"Security policy blocks import from '{node.module}' in sandbox.")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                raise ValueError(f"Security policy blocks builtin call '{node.func.id}()' in sandbox.")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"Security policy blocks dunder attribute '{node.attr}' in sandbox.")


def execute_python_sandbox(parquet_path: str | Path, code: str) -> dict[str, Any]:
    """Execute validated analytical Python code in a short-lived isolated subprocess."""
    validate_python_ast(code)
    parquet_abs = str(Path(parquet_path).resolve())

    with tempfile.TemporaryDirectory(prefix="dg_sandbox_") as tmp:
        tmp_path = Path(tmp)
        user_script = tmp_path / "user_code.py"
        user_script.write_text(code, encoding="utf-8")

        runner_script = tmp_path / "runner.py"
        result_file = tmp_path / "result.json"
        runner_code = f'''
import json, sys, traceback
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

df = pd.read_parquet({parquet_abs!r})
env = {{"df": df, "pd": pd, "np": np, "px": px, "go": go, "result": None, "fig": None}}
out = {{"ok": True, "stdout": "", "table": None, "figure": None, "error": None}}

import io, contextlib
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        code_text = open({str(user_script)!r}, "r", encoding="utf-8").read()
        exec(compile(code_text, "<workspace>", "exec"), env, env)
    out["stdout"] = buf.getvalue()[:12000]
    res = env.get("result")
    if isinstance(res, pd.DataFrame):
        out["table"] = {{"columns": list(res.columns), "rows": res.head(100).fillna("").to_dict(orient="records")}}
    elif isinstance(res, pd.Series):
        out["table"] = {{"columns": [res.name or "value"], "rows": res.head(100).fillna("").to_frame().to_dict(orient="records")}}
    elif res is not None:
        out["stdout"] = (out["stdout"] + "\\n" + str(res)).strip()
    fig = env.get("fig")
    if fig is not None and hasattr(fig, "to_json"):
        out["figure"] = json.loads(fig.to_json())
except Exception as exc:
    out["ok"] = False
    out["stdout"] = buf.getvalue()[:4000]
    out["error"] = str(exc)

with open({str(result_file)!r}, "w", encoding="utf-8") as f:
    json.dump(out, f, default=str)
'''
        runner_script.write_text(runner_code, encoding="utf-8")

        try:
            subprocess.run(
                [sys.executable, "-I", str(runner_script)],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=settings.python_timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "stdout": "",
                "table": None,
                "figure": None,
                "error": f"Execution exceeded sandbox timeout of {settings.python_timeout_seconds}s.",
            }

        if not result_file.exists():
            return {"ok": False, "stdout": "", "table": None, "figure": None, "error": "Sandbox exited without output."}
        return json.loads(result_file.read_text(encoding="utf-8"))
