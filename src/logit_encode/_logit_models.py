"""Logit models fit on dummy-coded categories and the encodings they imply.

The models are fit on aggregated data: every distinct combination of category
codes and outcome becomes one row, weighted by how often it occurs. Because a
logit model's likelihood is a sum over rows, this gives the same estimates as
fitting on the raw rows, but it is far faster when the categories repeat
(which is the point of encoding them).

Contents:
    ENCODINGS: the encodings that a fitted model can produce.
    MODELS: the ways the categorical columns can enter the logit model.
    BACKENDS: the libraries that can fit the logit model.
    REFERENCES: the ways a column's reference level can be chosen.
    AggregatedData: distinct rows of category codes and outcomes, with counts.
    DummyDesign: dummy-coded design matrix for aggregated category codes.
    LogitEncodings: per-column mappings from category codes to encoded values.
    aggregate: collapses category codes and outcomes into weighted rows.
    build_design: dummy-codes aggregated category codes.
    fit_logit: fits a (penalized) logit model with sklearn or statsmodels.
    compute_encodings: turns a fitted logit model into encoded values.
    fit_encodings: fits the logit model(s) and returns the encodings.

"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import sparse
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

Encoding = Literal['coefficient', 'log_odds', 'marginal_effect']
Model = Literal['univariate', 'joint']
Backend = Literal['sklearn', 'statsmodels']
Reference = Literal['most_frequent', 'first'] | None

ENCODINGS: tuple[str, ...] = ('coefficient', 'log_odds', 'marginal_effect')
MODELS: tuple[str, ...] = ('univariate', 'joint')
BACKENDS: tuple[str, ...] = ('sklearn', 'statsmodels')
REFERENCES: tuple[str | None, ...] = ('most_frequent', 'first', None)

# Largest number of cells in one block of the marginal effect computation. It
# bounds memory use (8 bytes per cell) without slowing the computation much.
_MAX_BLOCK_CELLS: int = 2_000_000


""" Data Containers """


@dataclasses.dataclass
class AggregatedData:
    """Distinct rows of category codes and outcomes, with their counts.

    Args:
        codes: integer category codes, one row per distinct combination of
            codes and outcome, one column per categorical column.
        target: binary (0 or 1) outcome of each distinct row.
        weights: number of raw rows that each distinct row stands for.

    """

    codes: np.ndarray
    target: np.ndarray
    weights: np.ndarray

    """ Properties """

    @property
    def total(self) -> float:
        """Returns the number of raw rows that the data stands for.

        Returns:
            The sum of `weights`.

        """
        return float(self.weights.sum())


@dataclasses.dataclass
class DummyDesign:
    """Dummy-coded design matrix for aggregated category codes.

    Args:
        matrix: sparse matrix with one row per distinct row of the data and
            one column per non-reference level of every categorical column.
        levels: for each categorical column, its sorted level codes.
        positions: for each categorical column, the index into `levels` of
            the level that each distinct row has.
        dummy_columns: for each categorical column, the column of `matrix`
            that holds each level's dummy, or -1 for the reference level.

    """

    matrix: sparse.csr_matrix
    levels: list[np.ndarray]
    positions: list[np.ndarray]
    dummy_columns: list[np.ndarray]


@dataclasses.dataclass
class LogitEncodings:
    """Per-column mappings from category codes to encoded values.

    Args:
        mappings: for each categorical column, a series whose index is the
            category codes seen in fitting and whose values are the encoded
            values.
        priors: for each categorical column, the encoded value for a category
            the model did not see: the average encoded value over the rows
            used in fitting.
        n_iter: largest number of solver iterations that any of the models
            used.

    """

    mappings: list[pd.Series]
    priors: list[float]
    n_iter: int = 0


""" Public Functions """


def aggregate(codes: np.ndarray, target: np.ndarray) -> AggregatedData:
    """Collapses category codes and outcomes into weighted distinct rows.

    Args:
        codes: integer category codes with one row per observation and one
            column per categorical column.
        target: binary (0 or 1) outcome of each observation.

    Returns:
        The distinct rows of `codes` and `target`, with their counts.

    """
    frame = pd.DataFrame(codes)
    frame.columns = list(range(codes.shape[1]))
    frame['__target__'] = target
    counts = frame.groupby(list(frame.columns), sort = False).size()
    distinct = counts.index.to_frame(index = False).to_numpy(dtype = np.int64)
    return AggregatedData(
        codes = distinct[:, :-1],
        target = distinct[:, -1],
        weights = counts.to_numpy(dtype = np.float64))


def build_design(data: AggregatedData, reference: Reference) -> DummyDesign:
    """Dummy-codes aggregated category codes.

    Args:
        data: aggregated category codes and outcomes.
        reference: how to choose each column's reference level, which gets no
            dummy: 'most_frequent' (the level with the most rows), 'first'
            (the lowest code), or None (every level gets a dummy).

    Raises:
        ValueError: if `reference` is not one of `REFERENCES`.

    Returns:
        The dummy-coded design.

    """
    if reference not in REFERENCES:
        raise ValueError(
            f'reference must be one of {REFERENCES}, not {reference!r}')
    blocks: list[sparse.csr_matrix] = []
    levels: list[np.ndarray] = []
    positions: list[np.ndarray] = []
    dummy_columns: list[np.ndarray] = []
    offset = 0
    n_rows = data.codes.shape[0]
    for column in range(data.codes.shape[1]):
        column_levels, column_positions = np.unique(
            data.codes[:, column], return_inverse = True)
        n_levels = column_levels.size
        has_dummy = np.ones(n_levels, dtype = bool)
        if reference is not None:
            has_dummy[_reference_position(
                positions = column_positions,
                weights = data.weights,
                n_levels = n_levels,
                reference = reference)] = False
        n_dummies = int(has_dummy.sum())
        columns = np.full(n_levels, -1, dtype = np.int64)
        columns[has_dummy] = offset + np.arange(n_dummies)
        rows = np.flatnonzero(has_dummy[column_positions])
        block = sparse.csr_matrix(
            (np.ones(rows.size),
             (rows, columns[column_positions[rows]] - offset)),
            shape = (n_rows, n_dummies))
        blocks.append(block)
        levels.append(column_levels)
        positions.append(column_positions)
        dummy_columns.append(columns)
        offset += n_dummies
    matrix = sparse.hstack(blocks, format = 'csr')
    return DummyDesign(
        matrix = matrix,
        levels = levels,
        positions = positions,
        dummy_columns = dummy_columns)


def fit_logit(
    *,
    design: DummyDesign,
    data: AggregatedData,
    backend: Backend,
    C: float | None,
    l1_ratio: float,
    max_iter: int) -> tuple[float, np.ndarray, int]:
    """Fits a (penalized) logit model with sklearn or statsmodels.

    Both backends minimize the same objective, so they give the same
    estimates up to the solvers' tolerances: the summed log loss plus
    `1 / C` times the elastic net penalty
    `l1_ratio * |b| + (1 - l1_ratio) / 2 * b'b` on the dummy coefficients.
    The intercept is never penalized.

    Args:
        design: dummy-coded design matrix.
        data: aggregated outcomes and weights that match `design`.
        backend: 'sklearn' (`sklearn.linear_model.LogisticRegression`) or
            'statsmodels' (`statsmodels.api.GLM` with a binomial family and
            logit link, which is the same model as `statsmodels.api.Logit`
            but accepts the frequency weights of aggregated data).
        C: inverse strength of the penalty, or None for no penalty.
        l1_ratio: share of the penalty that is L1 (lasso) rather than L2
            (ridge), from 0 to 1.
        max_iter: largest number of solver iterations.

    Raises:
        ValueError: if `backend` is not one of `BACKENDS`.

    Returns:
        The intercept, the dummy coefficients (in the order of the columns of
        `design.matrix`), and the number of solver iterations. statsmodels'
        elastic net does not report its iterations, so `max_iter` is
        returned for it.

    """
    if design.matrix.shape[1] == 0:
        intercept = _logit(_weighted_mean(data.target, data.weights))
        return intercept, np.zeros(0), 1
    if backend == 'sklearn':
        return _fit_sklearn(
            design = design,
            data = data,
            C = C,
            l1_ratio = l1_ratio,
            max_iter = max_iter)
    if backend == 'statsmodels':
        return _fit_statsmodels(
            design = design,
            data = data,
            C = C,
            l1_ratio = l1_ratio,
            max_iter = max_iter)
    raise ValueError(f'backend must be one of {BACKENDS}, not {backend!r}')


def compute_encodings(
    *,
    design: DummyDesign,
    data: AggregatedData,
    intercept: float,
    coefficients: np.ndarray,
    encoding: Encoding) -> LogitEncodings:
    """Turns a fitted logit model into encoded values for every level.

    For a column j and level l, with b(l) the level's coefficient (0 for the
    reference level) and base(i) the linear predictor for row i without
    column j's contribution:

    * 'coefficient' is b(l), the log odds ratio of level l against the
      reference level.
    * 'log_odds' is b(l) plus the average of base(i): the average log odds of
      the outcome when column j is set to level l. In a univariate model,
      this is the intercept plus b(l).
    * 'marginal_effect' is the average over rows of
      P(y = 1 | base(i) + b(l)) - P(y = 1 | base(i)): the average discrete
      change in the probability of the outcome from moving column j from the
      reference level to level l, holding the other columns as observed.

    Args:
        design: dummy-coded design matrix used to fit the model.
        data: aggregated data used to fit the model.
        intercept: fitted intercept.
        coefficients: fitted dummy coefficients.
        encoding: one of `ENCODINGS`.

    Raises:
        ValueError: if `encoding` is not one of `ENCODINGS`.

    Returns:
        The encodings for every categorical column.

    """
    if encoding not in ENCODINGS:
        raise ValueError(
            f'encoding must be one of {ENCODINGS}, not {encoding!r}')
    predictor = intercept + design.matrix @ coefficients
    mappings: list[pd.Series] = []
    priors: list[float] = []
    for column, column_levels in enumerate(design.levels):
        level_coefficients = _level_coefficients(
            coefficients = coefficients,
            dummy_columns = design.dummy_columns[column])
        positions = design.positions[column]
        base = predictor - level_coefficients[positions]
        if encoding == 'coefficient':
            values = level_coefficients
        elif encoding == 'log_odds':
            values = level_coefficients + _weighted_mean(base, data.weights)
        else:
            values = _marginal_effects(
                base = base,
                weights = data.weights,
                level_coefficients = level_coefficients)
        level_weights = np.bincount(
            positions,
            weights = data.weights,
            minlength = column_levels.size)
        mappings.append(pd.Series(values, index = column_levels))
        priors.append(_weighted_mean(values, level_weights))
    return LogitEncodings(mappings = mappings, priors = priors)


def fit_encodings(
    *,
    codes: np.ndarray,
    target: np.ndarray,
    encoding: Encoding,
    model: Model,
    backend: Backend,
    C: float | None,
    l1_ratio: float,
    reference: Reference,
    max_iter: int) -> LogitEncodings:
    """Fits the logit model(s) and returns the encodings they imply.

    Args:
        codes: integer category codes with one row per observation and one
            column per categorical column.
        target: binary (0 or 1) outcome of each observation.
        encoding: one of `ENCODINGS`.
        model: 'univariate' (a separate logit model for each column) or
            'joint' (one logit model with every column's dummies, so each
            column's values are adjusted for the other columns).
        backend: one of `BACKENDS`.
        C: inverse strength of the penalty, or None for no penalty.
        l1_ratio: share of the penalty that is L1 rather than L2.
        reference: how to choose each column's reference level.
        max_iter: largest number of solver iterations.

    Raises:
        ValueError: if `model` is not one of `MODELS`.

    Returns:
        The encodings for every column of `codes`.

    """
    if model == 'joint':
        column_sets = [list(range(codes.shape[1]))]
    elif model == 'univariate':
        column_sets = [[column] for column in range(codes.shape[1])]
    else:
        raise ValueError(f'model must be one of {MODELS}, not {model!r}')
    mappings: list[pd.Series] = []
    priors: list[float] = []
    # With no columns to encode, the model is intercept-only, whose estimate
    # has a closed form that counts as one iteration.
    n_iter = 1
    for columns in column_sets:
        data = aggregate(codes = codes[:, columns], target = target)
        design = build_design(data = data, reference = reference)
        intercept, coefficients, model_iter = fit_logit(
            design = design,
            data = data,
            backend = backend,
            C = C,
            l1_ratio = l1_ratio,
            max_iter = max_iter)
        encodings = compute_encodings(
            design = design,
            data = data,
            intercept = intercept,
            coefficients = coefficients,
            encoding = encoding)
        mappings.extend(encodings.mappings)
        priors.extend(encodings.priors)
        n_iter = max(n_iter, model_iter)
    return LogitEncodings(
        mappings = mappings,
        priors = priors,
        n_iter = n_iter)


""" Private Functions """


def _fit_sklearn(
    *,
    design: DummyDesign,
    data: AggregatedData,
    C: float | None,
    l1_ratio: float,
    max_iter: int) -> tuple[float, np.ndarray, int]:
    """Fits the logit model with `sklearn.linear_model.LogisticRegression`.

    The L-BFGS solver fits L2-penalized and unpenalized models, and SAGA fits
    models with an L1 penalty. SAGA's step size shrinks with the largest
    sample weight, so it diverges on aggregated data whose frequency weights
    are large. The weights are therefore divided by their largest value and
    `C` is multiplied by it, which leaves the objective unchanged.

    Args:
        design: dummy-coded design matrix.
        data: aggregated outcomes and weights that match `design`.
        C: inverse strength of the penalty, or None for no penalty.
        l1_ratio: share of the penalty that is L1 rather than L2.
        max_iter: largest number of solver iterations.

    Returns:
        The intercept, the dummy coefficients, and the number of solver
        iterations.

    """
    scale = float(data.weights.max())
    solver = 'lbfgs' if l1_ratio == 0 or C is None else 'saga'
    estimator = LogisticRegression(
        C = np.inf if C is None else C * scale,
        l1_ratio = l1_ratio,
        solver = solver,
        max_iter = max_iter,
        tol = 1e-6)
    with warnings.catch_warnings():
        # An unpenalized model of a level that has only one outcome does not
        # converge, since its coefficient grows without bound.
        warnings.simplefilter('ignore', category = ConvergenceWarning)
        estimator.fit(
            design.matrix,
            data.target,
            sample_weight = data.weights / scale)
    return (
        float(estimator.intercept_[0]),
        estimator.coef_[0].copy(),
        int(np.max(estimator.n_iter_)))


def _fit_statsmodels(
    *,
    design: DummyDesign,
    data: AggregatedData,
    C: float | None,
    l1_ratio: float,
    max_iter: int) -> tuple[float, np.ndarray, int]:
    """Fits the logit model with `statsmodels.api.GLM`.

    statsmodels' elastic net divides the log likelihood by the number of rows
    in the model (here, the distinct rows) rather than by the summed
    frequency weights, so the penalty is scaled by that number to match
    sklearn's objective.

    Args:
        design: dummy-coded design matrix.
        data: aggregated outcomes and weights that match `design`.
        C: inverse strength of the penalty, or None for no penalty.
        l1_ratio: share of the penalty that is L1 rather than L2.
        max_iter: largest number of solver iterations.

    Returns:
        The intercept, the dummy coefficients, and the number of solver
        iterations (`max_iter` for the elastic net, which does not report
        them).

    """
    exog = np.column_stack(
        [np.ones(design.matrix.shape[0]), design.matrix.toarray()])
    glm = sm.GLM(
        data.target,
        exog,
        family = sm.families.Binomial(),
        freq_weights = data.weights)
    with warnings.catch_warnings():
        # Unpenalized models of levels that have only one outcome warn about
        # perfect separation, which the penalty is there to prevent.
        warnings.simplefilter('ignore')
        if C is None:
            results = glm.fit(maxiter = max_iter)
            params = results.params
            n_iter = int(results.fit_history['iteration'])
        else:
            alpha = np.full(exog.shape[1], 1 / (C * glm.nobs))
            alpha[0] = 0.0
            params = glm.fit_regularized(
                method = 'elastic_net',
                alpha = alpha,
                L1_wt = l1_ratio,
                maxiter = max_iter).params
            n_iter = max_iter
    params = np.asarray(params, dtype = np.float64)
    return float(params[0]), params[1:], max(n_iter, 1)


def _level_coefficients(
    coefficients: np.ndarray,
    dummy_columns: np.ndarray) -> np.ndarray:
    """Returns the coefficient of every level of one column.

    Args:
        coefficients: fitted dummy coefficients.
        dummy_columns: the dummy column of each level, or -1 for the
            reference level.

    Returns:
        Each level's coefficient, with 0 for the reference level.

    """
    has_dummy = dummy_columns >= 0
    values = np.zeros(dummy_columns.size)
    values[has_dummy] = coefficients[dummy_columns[has_dummy]]
    return values


def _logit(probability: float) -> float:
    """Returns the log odds of a probability, kept finite.

    Args:
        probability: a probability from 0 to 1.

    Returns:
        The log odds of `probability`, clipped away from 0 and 1.

    """
    clipped = min(max(probability, 1e-12), 1 - 1e-12)
    return float(np.log(clipped / (1 - clipped)))


def _marginal_effects(
    base: np.ndarray,
    weights: np.ndarray,
    level_coefficients: np.ndarray) -> np.ndarray:
    """Returns each level's average discrete change in probability.

    The rows are handled in blocks so that the rows-by-levels matrix of
    probabilities never holds more than `_MAX_BLOCK_CELLS` cells.

    Args:
        base: linear predictor of each distinct row without the column's
            contribution.
        weights: number of raw rows that each distinct row stands for.
        level_coefficients: coefficient of each level of the column.

    Returns:
        For each level, the weighted average over rows of
        `expit(base + coefficient) - expit(base)`.

    """
    # Rows that share a base value contribute the same terms, so they are
    # combined first. In a univariate model, every row shares one value.
    unique_base, inverse = np.unique(base, return_inverse = True)
    unique_weights = np.bincount(inverse, weights = weights)
    block_size = max(1, _MAX_BLOCK_CELLS // max(1, level_coefficients.size))
    totals = np.zeros(level_coefficients.size)
    for start in range(0, unique_base.size, block_size):
        block = unique_base[start:start + block_size]
        block_weights = unique_weights[start:start + block_size]
        changes = (
            expit(block[:, None] + level_coefficients[None, :])
            - expit(block)[:, None])
        totals += block_weights @ changes
    effects: np.ndarray = totals / weights.sum()
    return effects


def _reference_position(
    positions: np.ndarray,
    weights: np.ndarray,
    n_levels: int,
    reference: str) -> int:
    """Returns the index of a column's reference level.

    Args:
        positions: the index of the level that each distinct row has.
        weights: number of raw rows that each distinct row stands for.
        n_levels: number of levels in the column.
        reference: 'most_frequent' or 'first'.

    Returns:
        The index (into the column's sorted levels) of the reference level.

    """
    if reference == 'first':
        return 0
    counts = np.bincount(positions, weights = weights, minlength = n_levels)
    return int(np.argmax(counts))


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Returns the weighted mean of `values`.

    Args:
        values: values to average.
        weights: weight of each value.

    Returns:
        The weighted mean, or 0 if the weights sum to 0.

    """
    total = weights.sum()
    if total == 0:
        return 0.0
    return float(np.dot(values, weights) / total)
