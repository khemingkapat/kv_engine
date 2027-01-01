"""Minimal smoke tests for kv-engine package bootstrap."""

import kv_engine


def test_package_version() -> None:
    assert isinstance(kv_engine.__version__, str)
    assert kv_engine.__version__
