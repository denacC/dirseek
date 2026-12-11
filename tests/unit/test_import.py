import importlib


def test_package_imports():
    assert importlib.import_module("dirseek").__name__ == "dirseek"
