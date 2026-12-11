"""Validate YAML files without opening recordings or starting a run.

Catches misspelled keys, names and arguments, broken output contracts, and
models whose input does not match the dataset. Referenced packages and model
weights must exist. Patient files are not read.
"""

import argparse

from sleepwalker.cli.evaluate import build_analyses, read_config
from sleepwalker.cli.train import check_config
from sleepwalker.config import read_yaml


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sleepwalker check", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="+", help="Training or evaluation YAML files.")
    failed = False
    for path in parser.parse_args(argv).configs:
        try:
            config = read_yaml(path)
            if "analyses" in config:
                build_analyses(read_config(path)["analyses"])
            else:
                check_config(config)
            print(f"OK    {path}")
        except Exception as error:  # noqa: BLE001
            failed = True
            print(f"ERROR {path}: {type(error).__name__}: {error}")
    return int(failed)
