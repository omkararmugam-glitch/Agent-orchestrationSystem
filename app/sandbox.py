"""Runs short Python programs written by the agents, so counting, algebra and simulations are computed, not guessed.

Layers, because the code comes from a language model:
  1. an AST check: only maths-style imports, no file/network/process access, no dunder tricks;
  2. a separate process with an EMPTY environment (API keys never reach it), its own temp folder and isolated mode;
  3. CPU, memory, file-size and wall-clock limits.
"""
from __future__ import annotations

import ast
import subprocess
import sys
import tempfile

ALLOWED_IMPORTS = {"math", "cmath", "itertools", "functools", "collections", "fractions", "decimal", "statistics", "random",
                   "datetime", "calendar", "heapq", "bisect", "re", "string", "operator", "json", "sympy", "numpy", "typing", "copy",
                   "textwrap", "dataclasses", "enum", "numbers", "time"}
BLOCKED_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars", "getattr",
                 "setattr", "delattr", "memoryview", "help", "exit", "quit"}
# sympy helpers that evaluate strings or touch files
BLOCKED_ATTRS = {"sympify", "parse_expr", "lambdify", "preview", "autowrap", "ufuncify", "run_code", "sys", "os", "subprocess",
                 "builtins", "importlib", "modules", "f_globals", "f_builtins", "gi_frame", "cr_frame", "tb_frame", "f_back",
                 "bltns", "open", "eval", "exec", "codecs", "inspect", "io", "pathlib", "linecache", "tokenize", "types", "warnings",
                 "load", "loadtxt", "genfromtxt", "fromfile", "tofile", "save", "savetxt", "savez", "memmap", "DataSource",
                 "system", "popen", "socket", "ctypes", "getattr"}
TIMEOUT_SECONDS = 20
MAX_OUTPUT = 3000
NO_OUTPUT = "The program ran but printed nothing. Use print() to show the result."
ONLY_COMMENTS = "There is nothing to run: that was only comments. Reason in your reply and give your final answer now."

_PRELUDE = """import resource as _r
for _k, _v in (("RLIMIT_CPU", {cpu}), ("RLIMIT_AS", 1 << 30), ("RLIMIT_FSIZE", 1 << 20), ("RLIMIT_NOFILE", 64)):
    try: _r.setrlimit(getattr(_r, _k), (_v, _v))
    except Exception: pass
del _r
"""


def check(code: str) -> str | None:
    """Why this code may not run, or None."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e}"
    for node in ast.walk(tree):
        mods = [a.name for a in node.names] if isinstance(node, ast.Import) else \
            [node.module or "."] if isinstance(node, ast.ImportFrom) else []
        for m in mods:
            if m.split(".")[0] not in ALLOWED_IMPORTS or (isinstance(node, ast.ImportFrom) and node.level):
                return f"import of '{m}' is not allowed. Allowed modules: {', '.join(sorted(ALLOWED_IMPORTS))}"
        if isinstance(node, ast.ImportFrom) and any(a.name in BLOCKED_ATTRS or a.name.startswith("_") for a in node.names):
            return "that import is not allowed"
        if isinstance(node, ast.Name) and (node.id in BLOCKED_NAMES or (node.id.startswith("__") and node.id != "__name__")):
            return f"'{node.id}' is not allowed"
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in BLOCKED_ATTRS):
            return f"attribute '{node.attr}' is not allowed"
    return None


def _show_last_expression(code: str) -> str:
    """Like a notebook: a bare last expression is printed, since models often forget print()."""
    tree = ast.parse(code)
    last = tree.body[-1] if tree.body else None
    if isinstance(last, ast.Expr) and not (isinstance(last.value, ast.Call) and getattr(last.value.func, "id", "") == "print"):
        tree.body[-1] = ast.Expr(ast.Call(ast.Name("print", ast.Load()), [last.value], []))
        return ast.unparse(ast.fix_missing_locations(tree))
    return code


def _plain(code: str) -> str:
    return code.strip().removeprefix("```python").removeprefix("```").removesuffix("```").strip()


def _is_text(node: ast.AST) -> bool:
    return isinstance(node, ast.JoinedStr) or (isinstance(node, ast.Constant) and isinstance(node.value, str))


def computes(code: str) -> bool:
    """False for programs that only print remembered facts or the answer options (models like to "check" exam questions that
    way). Such a program proves nothing, so the answer still needs a second look from a strong model."""
    try:
        tree = ast.parse(_plain(code))
    except SyntaxError:
        return False
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.AugAssign, ast.While)):
            return True
        if isinstance(n, ast.BinOp) and not (_is_text(n.left) or _is_text(n.right)):
            return True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in {"sum", "sorted", "min", "max", "round", "pow", "divmod"}:
            return True
    return False


def run_code(code: str) -> str:
    code = _plain(code)
    if not any(line.strip() and not line.strip().startswith("#") for line in code.splitlines()):
        return ONLY_COMMENTS
    problem = check(code)
    if problem:
        return f"Error: {problem}"
    program = _PRELUDE.format(cpu=TIMEOUT_SECONDS) + _show_last_expression(code)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            # Code arrives on stdin, so a syntax trick cannot reach a file, and -I ignores the environment and cwd.
            p = subprocess.run([sys.executable, "-I", "-"], input=program, capture_output=True, text=True, cwd=tmp,
                               env={"HOME": tmp, "OPENBLAS_NUM_THREADS": "1"}, timeout=TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            return f"Error: the program ran longer than {TIMEOUT_SECONDS} seconds. Use a faster method."
    out = p.stdout.strip()
    if p.returncode != 0:
        err = p.stderr.strip().splitlines()
        return (out[-1000:] + "\n" if out else "") + "Error: " + (err[-1] if err else f"exit code {p.returncode}")
    if not out:
        return NO_OUTPUT
    return out if len(out) <= MAX_OUTPUT else out[:MAX_OUTPUT] + " …[output cut]"
