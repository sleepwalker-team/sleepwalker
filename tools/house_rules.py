"""Check the style rules in docs/about/style-guide.md that Ruff has no rule for."""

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


# Each group may import from its own line and the lines above, never from below.
LAYERS = [
    ["utils", "metrics", "contract", "prediction_transforms"],
    ["core"],
    ["datasets"],
    ["models", "config"],
    ["training"],
    ["trainer", "telemetry"],
    ["deployment"],
    ["trainer.Run"],  # connects everything, so it sits above the rest of trainer/
    ["cli"],
]

# Methods appear in this order; others may stand in between.
METHOD_ORDER = {
    "BaseModel": ["__init__", "encode", "feature_dim", "input_spec", "compute"],
    "BaseDataset": ["identify_patient", "__init__", "has_extra_target", "get_extra_event_df", "supported_events", "get_event_df"],
}


def find_layer(module: str) -> int | None:
    """Return the layer of a module such as ``sleepwalker.trainer.Run``."""
    parts = module.split(".")[1:]
    for length in (2, 1):
        for number, layer in enumerate(LAYERS):
            if ".".join(parts[:length]) in layer:
                return number
    return None


def check_imports(path: Path, tree: ast.Module) -> list[tuple[int, str]]:
    """Reject imports of a higher layer, and modules that no layer lists."""
    own = ".".join(path.relative_to("src").with_suffix("").parts).removesuffix(".__init__")
    if own == "sleepwalker":
        return []
    own_layer = find_layer(own)
    if own_layer is None:
        return [(1, f"add {own} to LAYERS in tools/house_rules.py")]
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            # `from sleepwalker.x import Y` may name a module Y.
            targets = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
        elif isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        else:
            continue
        for target in targets:
            layer = find_layer(target) if target.startswith("sleepwalker.") else None
            if layer is not None and layer > own_layer:
                problems.append((node.lineno, f"{own} must not import {target}, which builds on it; move the shared code down (see LAYERS in tools/house_rules.py)"))
                break
    return problems


def check_layout(path: Path, tree: ast.Module) -> list[tuple[int, str]]:
    """Models and datasets put their helpers first and their methods in a fixed order."""
    problems = []
    main_line = None
    for node in tree.body:
        bases = {ast.unparse(base) for base in node.bases} if isinstance(node, ast.ClassDef) else set()
        kind = "BaseModel" if bases & {"BaseModel", "EmbeddingModel", "ClassifierModel"} else "BaseDataset" if "BaseDataset" in bases else None
        if isinstance(node, ast.ClassDef) and kind:
            main_line = node.lineno
            order = METHOD_ORDER[kind]
            methods = [item for item in node.body if isinstance(item, ast.FunctionDef) and item.name in order]
            for before, after in zip(methods, methods[1:]):
                if order.index(before.name) > order.index(after.name):
                    problems.append((after.lineno, f"{node.name}: {after.name}() belongs before {before.name}(); the order is {', '.join(order)}"))
        elif main_line is not None and isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            problems.append((node.lineno, f"{node.name} belongs above the model or dataset class"))
    return problems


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
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for line, message in check_imports(path, tree):
            problems.append(f"{path}:{line}: {message}")
        if path.name not in {"BaseModel.py", "Basedataset.py"} and path.parent.name in {"models", "datasets"}:
            for line, message in check_layout(path, tree):
                problems.append(f"{path}:{line}: {message}")
        for node in ast.walk(tree):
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
