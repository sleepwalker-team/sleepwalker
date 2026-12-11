"""Check the AGENTS.md rules that Ruff has no rule for."""

from pathlib import Path
import re
import sys

RULES = [
    (re.compile(r"^\s*(async )?def _[a-z]"), ("src", "tests"), "function names must not start with an underscore"),
    (re.compile(r"getattr\(self,"), ("src",), "do not use getattr for a class's own members"),
]

failed = False
for pattern, folders, message in RULES:
    for folder in folders:
        for path in sorted(Path(folder).rglob("*.py")):
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if pattern.search(line):
                    print(f"{path}:{number}: {message}")
                    failed = True
sys.exit(failed)
