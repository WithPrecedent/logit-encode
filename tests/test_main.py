"""Tests of the package's public interface."""

from __future__ import annotations

import doctest

import logit_encode
from logit_encode import logit_encoder


def test_version() -> None:
    """The package has a version."""
    assert logit_encode.__version__ == '0.1.1'


def test_public_names() -> None:
    """The package exports only `LogitEncoder`."""
    assert logit_encode.__all__ == ['LogitEncoder']
    assert logit_encode.LogitEncoder is logit_encoder.LogitEncoder


def test_docstring_examples() -> None:
    """The examples in the docstrings run and give the shown results."""
    results = doctest.testmod(logit_encoder)
    assert results.attempted > 0
    assert results.failed == 0
