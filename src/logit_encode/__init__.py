"""Encodes categories with values from a logit model of a categorical outcome.

The values can be the model's coefficients, marginal effects, or log odds.

Contents:
    LogitEncoder: encodes categories with the coefficients, marginal effects,
        or log odds from a logit model of a categorical outcome.

"""

from __future__ import annotations

__version__ = '0.1.0'

__author__: str = 'Corey Rayburn Yung'

__all__: list[str] = ['LogitEncoder']

from .logit_encoder import LogitEncoder
