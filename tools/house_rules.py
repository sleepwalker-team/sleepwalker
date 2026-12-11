"""Check the style rules in docs/about/contributing.md that Ruff has no rule for."""

import ast
from pathlib import Path
import re
import sys

SRC = ["src/**/*.py"]
LINE_RULES = [
    (r"^\s*(async )?def _[a-z]", ["src/**/*.py", "tests/**/*.py"], "function names must not start with an underscore"),
    (r"getattr\(self,", SRC, "do not use getattr for a class's own members"),
    (r"^\s+-{4,}$", SRC, "use Google docstring sections such as `Args:`, without underlines"),
    (r"def (forward|encode|compute)\(.*(: |-> )torch\.Tensor[,):]", ["src/sleepwalker/models/*.py", "src/sleepwalker/trainer/losses.py"], "name the tensor's shape, such as Float[torch.Tensor, \"batch time channels\"]"),
    (r"\.squeeze\(\)", SRC, "name the dimension, as in squeeze(-1): a bare squeeze also drops the batch axis of a single sample"),
    (r"\.compute\(", ["src/sleepwalker/[!m]*/**/*.py"], "call model(x): compute() skips the model's preprocessors"),
]


def check_function(node: ast.FunctionDef) -> str | None:
    """Reject `**kwargs` that the function accepts but never reads."""
    if node.args.kwarg is None:
        return None
    if any(isinstance(child, ast.Name) and child.id == node.args.kwarg.arg for child in ast.walk(node)):
        return None
    return f"{node.name}() ignores **{node.args.kwarg.arg}, so a misspelled argument goes unnoticed; remove it"


def check_call(node: ast.Call) -> str | None:
    """Reject x.permute(...).reshape(...), which can hide a wrong axis order."""
    if not isinstance(node.func, ast.Attribute) or node.func.attr not in {"reshape", "view", "flatten"}:
        return None
    inner = node.func.value
    while isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute):
        if inner.func.attr in {"permute", "transpose", "movedim", "swapaxes"}:
            return "use einops.rearrange, which names the axes, to reorder and reshape a tensor"
        inner = inner.func.value
    return None


def find_problems() -> list[str]:
    problems = []
    for pattern, globs, message in LINE_RULES:
        for path in sorted(path for glob in globs for path in Path().glob(glob)):
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if re.search(pattern, line):
                    problems.append(f"{path}:{number}: {message}")
    for path in sorted(Path("src").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            message = None
            if isinstance(node, ast.FunctionDef):
                message = check_function(node)
            elif isinstance(node, ast.Call):
                message = check_call(node)
            if message:
                problems.append(f"{path}:{node.lineno}: {message}")
    return problems


problems = find_problems()
print("\n".join(problems))
sys.exit(bool(problems))
