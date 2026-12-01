"""The encoders that are compared in the benchmarks.

Every encoder in `category_encoders` is included, with its default settings,
along with sklearn's cross-fitted `TargetEncoder` as a reference point and
`LogitEncoder` with each combination of encoding, model, and backend.

Some encoders cannot run on some datasets in a reasonable time or memory:
encoders that make one column per category (such as one-hot encoding) on
columns with thousands of categories, and models that build a dense design
matrix with a column per category (`LogitEncoder`'s statsmodels backend and
`GLMMEncoder`, whose mixed model is also fit by statsmodels) on such columns.
Those runs are skipped, and the reason is recorded.

Contents:
    MAX_WIDTH: largest number of output columns an encoder may make.
    MAX_DENSE_LEVELS: largest number of categories that a model with a dense
        design matrix may have.
    EncoderSpec: how to build one encoder and when to skip it.
    ENCODERS: the encoders that are compared.

"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import category_encoders as ce
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import TargetEncoder

from logit_encode import LogitEncoder

MAX_WIDTH: int = 1_000
MAX_DENSE_LEVELS: int = 1_000


@dataclasses.dataclass(frozen = True)
class EncoderSpec:
    """How to build one encoder and when to skip it.

    Args:
        name: name of the encoder in the results.
        family: library the encoder comes from: 'category_encoders',
            'sklearn', or 'logit_encode'.
        build: makes the encoder from the names of the categorical columns.
        skip: returns why the encoder is skipped for columns with the given
            numbers of categories, or None if it is not skipped.

    """

    name: str
    family: str
    build: Callable[[list[str]], Any]
    skip: Callable[[list[int]], str | None] = lambda levels: None


""" Skip Rules """


def _too_wide(width: int) -> str | None:
    """Returns why an encoder that makes `width` columns is skipped.

    Args:
        width: number of output columns.

    Returns:
        The reason, or None if `width` is at most `MAX_WIDTH`.

    """
    if width > MAX_WIDTH:
        return f'{width:,} columns (limit {MAX_WIDTH:,})'
    return None


def _one_column_per_level(levels: list[int]) -> str | None:
    """Skips encoders with one output column per category.

    Args:
        levels: number of categories in each categorical column.

    Returns:
        The reason to skip, or None.

    """
    return _too_wide(sum(levels))


def _binary_digits(levels: list[int]) -> str | None:
    """Skips encoders with one output column per binary digit.

    Args:
        levels: number of categories in each categorical column.

    Returns:
        The reason to skip, or None.

    """
    return _too_wide(sum(math.ceil(math.log2(n + 2)) for n in levels))


def _dense_joint(levels: list[int]) -> str | None:
    """Skips a statsmodels joint model that is too large to fit densely.

    Args:
        levels: number of categories in each categorical column.

    Returns:
        The reason to skip, or None.

    """
    if sum(levels) > MAX_DENSE_LEVELS:
        return (f'{sum(levels):,} dummies in a dense model (limit '
                f'{MAX_DENSE_LEVELS:,})')
    return None


def _dense_univariate(levels: list[int]) -> str | None:
    """Skips per-column models that are too large to fit densely.

    Args:
        levels: number of categories in each categorical column.

    Returns:
        The reason to skip, or None.

    """
    if max(levels, default = 0) > MAX_DENSE_LEVELS:
        return (f'{max(levels):,} dummies in a dense model (limit '
                f'{MAX_DENSE_LEVELS:,})')
    return None


""" Builders """


def _category_encoder(
    encoder_class: type,
    **kwargs: Any) -> Callable[[list[str]], Any]:
    """Returns a builder for a `category_encoders` encoder.

    Args:
        encoder_class: the encoder class.
        **kwargs: settings other than `cols`.

    Returns:
        A function that makes the encoder for the given columns.

    """
    def build(cols: list[str]) -> Any:
        """Makes the encoder for the given columns.

        Args:
            cols: categorical columns to encode.

        Returns:
            The encoder.

        """
        return encoder_class(cols = cols, **kwargs)
    return build


def _sklearn_target_encoder(cols: list[str]) -> ColumnTransformer:
    """Makes sklearn's `TargetEncoder` for the categorical columns.

    Args:
        cols: categorical columns to encode.

    Returns:
        A column transformer that target encodes `cols` and passes the other
        columns through.

    """
    transformer = ColumnTransformer(
        [('target', TargetEncoder(target_type = 'binary', random_state = 0),
          cols)],
        remainder = 'passthrough',
        verbose_feature_names_out = False)
    return transformer.set_output(transform = 'pandas')


def _logit_encoder(**kwargs: Any) -> Callable[[list[str]], LogitEncoder]:
    """Returns a builder for a `LogitEncoder`.

    Args:
        **kwargs: settings other than `cols`.

    Returns:
        A function that makes the encoder for the given columns.

    """
    def build(cols: list[str]) -> LogitEncoder:
        """Makes the encoder for the given columns.

        Args:
            cols: categorical columns to encode.

        Returns:
            The encoder.

        """
        return LogitEncoder(cols = cols, random_state = 0, **kwargs)
    return build


def _category_encoder_specs() -> list[EncoderSpec]:
    """Returns every `category_encoders` encoder, with default settings.

    `HashingEncoder` uses one process, since its default of forking
    processes fails on Windows, and `GLMMEncoder` is told that the outcome is
    binary.

    Returns:
        The encoder specifications.

    """
    wide = _one_column_per_level
    specs = [
        ('BackwardDifference', ce.BackwardDifferenceEncoder, {}, wide),
        ('BaseN', ce.BaseNEncoder, {}, _binary_digits),
        ('Binary', ce.BinaryEncoder, {}, _binary_digits),
        ('CatBoost', ce.CatBoostEncoder, {}, None),
        ('Count', ce.CountEncoder, {}, None),
        ('CountTarget', ce.CountTargetEncoder, {}, None),
        ('GLMM', ce.GLMMEncoder, {'binomial_target': True},
         _dense_univariate),
        ('Gray', ce.GrayEncoder, {}, _binary_digits),
        ('Hashing', ce.HashingEncoder, {'max_process': 1}, None),
        ('Helmert', ce.HelmertEncoder, {}, wide),
        ('JamesStein', ce.JamesSteinEncoder, {}, None),
        ('LeaveOneOut', ce.LeaveOneOutEncoder, {}, None),
        ('MEstimate', ce.MEstimateEncoder, {}, None),
        ('MultiHot', ce.MultiHotEncoder, {}, wide),
        ('OneHot', ce.OneHotEncoder, {}, wide),
        ('Ordinal', ce.OrdinalEncoder, {}, None),
        ('Polynomial', ce.PolynomialEncoder, {}, wide),
        ('Quantile', ce.QuantileEncoder, {}, None),
        ('RankHot', ce.RankHotEncoder, {}, wide),
        ('Sum', ce.SumEncoder, {}, wide),
        ('Summary', ce.SummaryEncoder, {}, None),
        ('Target', ce.TargetEncoder, {}, None),
        ('WOE', ce.WOEEncoder, {}, None)]
    return [
        EncoderSpec(
            name = f'ce.{name}',
            family = 'category_encoders',
            build = _category_encoder(encoder_class, **kwargs),
            skip = skip or (lambda levels: None))
        for name, encoder_class, kwargs, skip in specs]


def _logit_encoder_specs() -> list[EncoderSpec]:
    """Returns `LogitEncoder` with every encoding, model, and backend.

    Two more settings add standard error and count columns to the log odds.

    Returns:
        The encoder specifications.

    """
    specs = []
    for backend in ('sklearn', 'statsmodels'):
        for model in ('univariate', 'joint'):
            for encoding in ('log_odds', 'coefficient', 'marginal_effect'):
                if backend == 'sklearn':
                    skip = None
                elif model == 'joint':
                    skip = _dense_joint
                else:
                    skip = _dense_univariate
                specs.append(EncoderSpec(
                    name = f'Logit.{encoding}.{model}.{backend}',
                    family = 'logit_encode',
                    build = _logit_encoder(
                        encoding = encoding,
                        model = model,
                        backend = backend),
                    skip = skip or (lambda levels: None)))
    # The log odds settings again, with standard error and count columns.
    for model in ('univariate', 'joint'):
        specs.append(EncoderSpec(
            name = f'Logit.log_odds.{model}.sklearn.uncertainty',
            family = 'logit_encode',
            build = _logit_encoder(
                encoding = 'log_odds',
                model = model,
                backend = 'sklearn',
                return_uncertainty = True)))
    return specs


ENCODERS: tuple[EncoderSpec, ...] = (
    *_logit_encoder_specs(),
    EncoderSpec(
        name = 'sklearn.Target',
        family = 'sklearn',
        build = _sklearn_target_encoder),
    *_category_encoder_specs())
