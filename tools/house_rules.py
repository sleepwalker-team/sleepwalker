"""Check the style rules in docs/about/contributing.md that Ruff has no rule for."""

from pathlib import Path
import re
import sys

RULES = [
    (r"^\s*(async )?def _[a-z]", ["src/**/*.py", "tests/**/*.py"], "function names must not start with an underscore"),
    (r"getattr\(self,", ["src/**/*.py"], "do not use getattr for a class's own members"),
    (r"^\s+-{4,}$", ["src/**/*.py"], "use Google docstring sections such as `Args:`, without underlines"),
    (r"def (forward|encode|compute)\(.*(: |-> )torch\.Tensor[,):]", ["src/sleepwalker/models/*.py", "src/sleepwalker/trainer/losses.py"], "name the tensor's shape, such as Float[torch.Tensor, \"batch time channels\"]"),
]

failed = False
for pattern, globs, message in RULES:
    for path in sorted(path for glob in globs for path in Path().glob(glob)):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if re.search(pattern, line):
                print(f"{path}:{number}: {message}")
                failed = True
sys.exit(failed)
