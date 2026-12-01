"""Benchmarks of `LogitEncoder` against the `category_encoders` encoders.

Run the benchmarks, then write the results tables into the documentation:

    uv run --group benchmarks python -m benchmarks.run
    uv run --group benchmarks python -m benchmarks.report

Contents:
    datasets: binary classification datasets from OpenML.
    encoders: the encoders that are compared.
    run: runs the benchmarks and saves the scores.
    report: turns the scores into the documentation's tables.

"""

from __future__ import annotations
