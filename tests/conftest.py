"""Check types and tensor shapes in every Sleepwalker function the tests call."""

from jaxtyping import install_import_hook

# Must run before anything imports sleepwalker.
install_import_hook("sleepwalker", "typecheck.check")


def pytest_addoption(parser):
    parser.addoption("--inference-models", help="Directory containing trusted real-model package subdirectories.")
