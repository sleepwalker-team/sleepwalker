def pytest_addoption(parser):
    parser.addoption("--inference-models", help="Directory containing trusted real-model package subdirectories.")
