"""Logit models fit on dummy-coded categories and the encodings they imply.

The models are fit on aggregated data: every distinct combination of category
codes and outcome becomes one row, weighted by how often it occurs. Because a
logit model's likelihood is a sum over rows, this gives the same estimates as
fitting on the raw rows, but it is far faster when the categories repeat
(which is the point of encoding them).

An outcome with K classes is modeled with K - 1 baseline-category logits,
one for each class against a reference class. Each is fit as a binary logit
on the rows with that class or the reference class (Begg and Gray, 1984),
which estimates the same coefficients as a multinomial logit and lets both
backends fit every model the same way. With two classes, this is the usual
binary logit.

Contents:
    ENCODINGS: the encodings that a fitted model can produce.
    MODELS: the ways the categorical columns can enter the logit model.
    BACKENDS: the libraries that can fit the logit model.
    REFERENCES: the ways a column's reference level can be chosen.
    AggregatedData: distinct rows of category codes and outcomes, with counts.
    DummyDesign: dummy-coded design matrix for aggregated category codes.
    ColumnEncoding: one column's encoded values, errors, and counts.
    LogitEncodings: the encodings of every column.
    aggregate: collapses category codes and outcomes into weighted rows.
    build_design: dummy-codes aggregated category codes.
    fit_logit: fits a (penalized) binary logit with sklearn or statsmodels.
    compute_encodings: turns fitted logit models into encoded values.
    fit_encodings: fits the logit models and returns the encodings.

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
        target: outcome class index (0 to K - 1) of each distinct row.
        weights: number of raw rows that each distinct row stands for.

    """

    codes: np.ndarray
    target: np.ndarray
    weights: np.ndarray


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
class _FittedLogit:
    """One fitted binary logit: a class against the reference class.

    Args:
        intercept: fitted intercept.
        coefficients: fitted dummy coefficients.
        n_iter: number of solver iterations.
        curvature: for the intercept and each dummy, the sum over the
            model's rows of `weight * p * (1 - p)`, the diagonal of the log
            likelihood's information matrix (used for standard errors).

    """

    intercept: float
    coefficients: np.ndarray
    n_iter: int
    curvature: np.ndarray


@dataclasses.dataclass
class ColumnEncoding:
    """One column's encoded values, standard errors, and counts.

    Args:
        estimates: encoded values, indexed by category code, with one column
            per modeled class (every class but the reference class).
        errors: standard errors of `estimates`, or None if they were not
            computed.
        counts: number of rows with each category code.
        prior: for each modeled class, the encoded value for a category the
            model did not see: the average encoded value over the rows.
        prior_error: for each modeled class, the standard error of the
            encoded value of a category with no rows, or None.

    """

    estimates: pd.DataFrame
    errors: pd.DataFrame | None
    counts: pd.Series
    prior: np.ndarray
    prior_error: np.ndarray | None


@dataclasses.dataclass
class LogitEncodings:
    """The encodings of every column.

    Args:
        columns: the encoding of each categorical column.
        n_iter: largest number of solver iterations that any model used.

    """

    columns: list[ColumnEncoding]
    n_iter: int = 0


""" Public Functions """


def aggregate(codes: np.ndarray, target: np.ndarray) -> AggregatedData:
    """Collapses category codes and outcomes into weighted distinct rows.

    Args:
        codes: integer category codes with one row per observation and one
            column per categorical column.
        target: outcome class index of each observation.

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
    if blocks:
        matrix = sparse.hstack(blocks, format = 'csr')
    else:
        matrix = sparse.csr_matrix((n_rows, 0))
    return DummyDesign(
        matrix = matrix,
        levels = levels,
        positions = positions,
        dummy_columns = dummy_columns)


def fit_logit(
    *,
    matrix: sparse.csr_matrix,
    target: np.ndarray,
    weights: np.ndarray,
    backend: Backend,
    C: float | None,
    l1_ratio: float,
    max_iter: int) -> tuple[float, np.ndarray, int]:
    """Fits a (penalized) binary logit with sklearn or statsmodels.

    Both backends minimize the same objective, so they give the same
    estimates up to the solvers' tolerances: the summed log loss plus
    `1 / C` times the elastic net penalty
    `l1_ratio * |b| + (1 - l1_ratio) / 2 * b'b` on the dummy coefficients.
    The intercept is never penalized.

    Args:
        matrix: dummy-coded design matrix.
        target: binary (0 or 1) outcome of each row of `matrix`.
        weights: frequency weight of each row of `matrix`.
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
        `matrix`), and the number of solver iterations. statsmodels' elastic
        net does not report its iterations, so `max_iter` is returned for
        it.

    """
    if backend not in BACKENDS:
        raise ValueError(
            f'backend must be one of {BACKENDS}, not {backend!r}')
    if matrix.shape[1] == 0:
        intercept = _logit(float(_weighted_mean(target, weights)))
        return intercept, np.zeros(0), 1
    fit = _fit_sklearn if backend == 'sklearn' else _fit_statsmodels
    return fit(
        matrix = matrix,
        target = target,
        weights = weights,
        C = C,
        l1_ratio = l1_ratio,
        max_iter = max_iter)


def compute_encodings(
    *,
    design: DummyDesign,
    data: AggregatedData,
    fits: list[_FittedLogit],
    encoding: Encoding,
    ridge: float,
    uncertainty: bool) -> list[ColumnEncoding]:
    """Turns fitted logit models into encoded values for every level.

    With one fitted model per modeled class k, for a column j and level l,
    with b(k, l) the level's coefficient (0 for the reference level) and
    base(k, i) the linear predictor of class k for row i without column j's
    contribution:

    * 'coefficient' is b(k, l), the log odds ratio of class k (against the
      reference class) for level l against the reference level.
    * 'log_odds' is b(k, l) plus the average of base(k, i): the average log
      odds of class k (against the reference class) when column j is set to
      level l. In a univariate model, it is the intercept plus b(k, l).
    * 'marginal_effect' is the average over rows of
      P(class k | base(i) + b(l)) - P(class k | base(i)): the average
      discrete change in the probability of class k from moving column j
      from the reference level to level l, holding the other columns as
      observed. The probabilities come from all of the classes' predictors
      together, so they are multinomial probabilities.

    The standard errors come from the inverse of each model's penalized
    information matrix. For a univariate model, this has a closed form,
    since every dummy only shares rows with the intercept. For a joint
    model, the information that dummies of different columns share is
    ignored, which is an approximation. The L1 part of an elastic net
    penalty is also ignored. The marginal effects' errors use the delta
    method.

    Args:
        design: dummy-coded design matrix used to fit the models.
        data: aggregated data used to fit the models.
        fits: the fitted model of each modeled class.
        encoding: one of `ENCODINGS`.
        ridge: the L2 penalty on each coefficient, `(1 - l1_ratio) / C`.
        uncertainty: whether to compute standard errors.

    Raises:
        ValueError: if `encoding` is not one of `ENCODINGS`.

    Returns:
        The encoding of every categorical column.

    """
    if encoding not in ENCODINGS:
        raise ValueError(
            f'encoding must be one of {ENCODINGS}, not {encoding!r}')
    predictors = np.column_stack(
        [fit.intercept + design.matrix @ fit.coefficients for fit in fits])
    columns = []
    for column, column_levels in enumerate(design.levels):
        positions = design.positions[column]
        dummy_columns = design.dummy_columns[column]
        # A last, virtual level with no rows and a coefficient of 0 gives
        # the standard error of a category that the model did not see.
        coefficients = np.column_stack([
            np.append(_level_values(fit.coefficients, dummy_columns), 0.0)
            for fit in fits])
        base = predictors - coefficients[positions]
        if encoding == 'coefficient':
            values = coefficients
        elif encoding == 'log_odds':
            values = coefficients + _weighted_mean(base, data.weights)
        else:
            values, gradients = _marginal_effects(
                base = base,
                weights = data.weights,
                coefficients = coefficients,
                gradients = uncertainty)
        errors = None
        if uncertainty:
            variances = np.column_stack([
                _coefficient_variances(
                    fit = fit,
                    dummy_columns = dummy_columns,
                    ridge = ridge,
                    with_intercept = encoding == 'log_odds')
                for fit in fits])
            if encoding == 'marginal_effect':
                variances = np.einsum(
                    'lkj,lj->lk', gradients ** 2, variances)
            errors = np.sqrt(variances)
            errors[~np.isfinite(errors)] = np.nan
        counts = np.bincount(
            positions,
            weights = data.weights,
            minlength = column_levels.size)
        frame = pd.DataFrame(values[:-1], index = column_levels)
        columns.append(ColumnEncoding(
            estimates = frame,
            errors = (
                None if errors is None
                else pd.DataFrame(errors[:-1], index = column_levels)),
            counts = pd.Series(counts, index = column_levels),
            prior = np.array([
                _weighted_mean(values[:-1, k], counts)
                for k in range(len(fits))]),
            prior_error = None if errors is None else errors[-1]))
    return columns


def fit_encodings(
    *,
    codes: np.ndarray,
    target: np.ndarray,
    reference_class: int,
    n_classes: int,
    encoding: Encoding,
    model: Model,
    backend: Backend,
    C: float | None,
    l1_ratio: float,
    reference: Reference,
    max_iter: int,
    uncertainty: bool) -> LogitEncodings:
    """Fits the logit models and returns the encodings they imply.

    Args:
        codes: integer category codes with one row per observation and one
            column per categorical column.
        target: outcome class index (0 to K - 1) of each observation.
        reference_class: index of the reference class.
        n_classes: number of classes of the outcome (every class gets a
            model but the reference class, even if `target` lacks it).
        encoding: one of `ENCODINGS`.
        model: 'univariate' (separate logit models for each column) or
            'joint' (logit models with every column's dummies, so each
            column's values are adjusted for the other columns).
        backend: one of `BACKENDS`.
        C: inverse strength of the penalty, or None for no penalty.
        l1_ratio: share of the penalty that is L1 rather than L2.
        reference: how to choose each column's reference level.
        max_iter: largest number of solver iterations.
        uncertainty: whether to compute standard errors.

    Raises:
        ValueError: if `model` is not one of `MODELS`.

    Returns:
        The encodings of every column of `codes`.

    """
    if model == 'joint':
        column_sets = [list(range(codes.shape[1]))]
    elif model == 'univariate':
        column_sets = [[column] for column in range(codes.shape[1])]
    else:
        raise ValueError(f'model must be one of {MODELS}, not {model!r}')
    classes = [k for k in range(n_classes) if k != reference_class]
    ridge = 0.0 if C is None else (1 - l1_ratio) / C
    columns: list[ColumnEncoding] = []
    # With no columns to encode, the model is intercept-only, whose estimate
    # has a closed form that counts as one iteration.
    n_iter = 1
    for column_set in column_sets:
        data = aggregate(codes = codes[:, column_set], target = target)
        design = build_design(data = data, reference = reference)
        fits = []
        for k in classes:
            rows = np.isin(data.target, [reference_class, k])
            binary = (data.target[rows] == k).astype(np.int64)
            matrix = design.matrix[rows]
            intercept, coefficients, iterations = fit_logit(
                matrix = matrix,
                target = binary,
                weights = data.weights[rows],
                backend = backend,
                C = C,
                l1_ratio = l1_ratio,
                max_iter = max_iter)
            fits.append(_FittedLogit(
                intercept = intercept,
                coefficients = coefficients,
                n_iter = iterations,
                curvature = _curvature(
                    matrix = matrix,
                    weights = data.weights[rows],
                    intercept = intercept,
                    coefficients = coefficients)))
            n_iter = max(n_iter, iterations)
        columns.extend(compute_encodings(
            design = design,
            data = data,
            fits = fits,
            encoding = encoding,
            ridge = ridge,
            uncertainty = uncertainty))
    return LogitEncodings(columns = columns, n_iter = n_iter)


""" Private Functions """


def _class_probabilities(predictors: np.ndarray) -> np.ndarray:
    """Returns the probabilities of the modeled classes.

    Args:
        predictors: linear predictors of the modeled classes (against the
            reference class) in the last axis.

    Returns:
        The probability of each modeled class: `expit` of the predictor with
        one modeled class, and the softmax with the reference class's
        predictor fixed at 0 with more.

    """
    if predictors.shape[-1] == 1:
        probabilities: np.ndarray = expit(predictors)
        return probabilities
    largest = np.maximum(predictors.max(axis = -1, keepdims = True), 0.0)
    exponents = np.exp(predictors - largest)
    total = np.exp(-largest) + exponents.sum(axis = -1, keepdims = True)
    return np.asarray(exponents / total)


def _coefficient_variances(
    fit: _FittedLogit,
    dummy_columns: np.ndarray,
    ridge: float,
    with_intercept: bool) -> np.ndarray:
    """Returns the variances of one column's coefficients in one model.

    The information matrix is restricted to the intercept and this column's
    dummies, holding the other columns' coefficients fixed. Since a column's
    dummies never share rows, this is an "arrowhead" matrix, whose inverse
    has a closed form. With `a` the intercept's information, `u` a dummy's
    information (which it shares with the intercept), `d = u + ridge` the
    dummy's penalized information, and `s = a - sum(u^2 / d)` over the
    column's dummies:

    * the variance of the dummy's coefficient is `1 / d + u^2 / (d^2 s)`,
    * the variance of the intercept plus the coefficient is
      `1 / d + (1 - u / d)^2 / s`, and
    * the variance of the intercept is `1 / s`.

    Args:
        fit: the fitted model.
        dummy_columns: the dummy column of each level of the column, or -1
            for the reference level.
        ridge: the L2 penalty on each coefficient.
        with_intercept: whether to return the variances of the intercept
            plus each coefficient (the log odds) rather than of the
            coefficients alone.

    Returns:
        The variance of each level's value, plus a last value for a level
        with no rows.

    """
    intercept_information = fit.curvature[0]
    has_dummy = dummy_columns >= 0
    shared = fit.curvature[1:][dummy_columns[has_dummy]]
    penalized = shared + ridge
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        ratio = np.where(penalized > 0, shared / penalized, 0.0)
        schur = intercept_information - np.sum(shared * ratio)
        level_shared = np.zeros(dummy_columns.size + 1)
        level_penalized = np.full(dummy_columns.size + 1, ridge)
        level_shared[:-1][has_dummy] = shared
        level_penalized[:-1][has_dummy] = penalized
        is_reference = np.append(~has_dummy, False)
        inverse = 1 / level_penalized
        if with_intercept:
            variances = (
                inverse + (1 - level_shared * inverse) ** 2 / schur)
            variances[is_reference] = 1 / schur
        else:
            variances = inverse + level_shared ** 2 * inverse ** 2 / schur
            variances[is_reference] = 0.0
    result: np.ndarray = variances
    return result


def _curvature(
    *,
    matrix: sparse.csr_matrix,
    weights: np.ndarray,
    intercept: float,
    coefficients: np.ndarray) -> np.ndarray:
    """Returns the diagonal of a fitted logit's information matrix.

    Args:
        matrix: dummy-coded design matrix of the model's rows.
        weights: frequency weight of each row.
        intercept: fitted intercept.
        coefficients: fitted dummy coefficients.

    Returns:
        The sum of `weight * p * (1 - p)` over all rows (for the intercept)
        and over the rows of each dummy.

    """
    probabilities = expit(intercept + matrix @ coefficients)
    information = weights * probabilities * (1 - probabilities)
    return np.concatenate(
        [[information.sum()], matrix.T @ information])


def _fit_sklearn(
    *,
    matrix: sparse.csr_matrix,
    target: np.ndarray,
    weights: np.ndarray,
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
        matrix: dummy-coded design matrix.
        target: binary outcome of each row.
        weights: frequency weight of each row.
        C: inverse strength of the penalty, or None for no penalty.
        l1_ratio: share of the penalty that is L1 rather than L2.
        max_iter: largest number of solver iterations.

    Returns:
        The intercept, the dummy coefficients, and the number of solver
        iterations.

    """
    scale = float(weights.max())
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
        estimator.fit(matrix, target, sample_weight = weights / scale)
    return (
        float(estimator.intercept_[0]),
        estimator.coef_[0].copy(),
        int(np.max(estimator.n_iter_)))


def _fit_statsmodels(
    *,
    matrix: sparse.csr_matrix,
    target: np.ndarray,
    weights: np.ndarray,
    C: float | None,
    l1_ratio: float,
    max_iter: int) -> tuple[float, np.ndarray, int]:
    """Fits the logit model with `statsmodels.api.GLM`.

    statsmodels' elastic net divides the log likelihood by the number of rows
    in the model (here, the distinct rows) rather than by the summed
    frequency weights, so the penalty is scaled by that number to match
    sklearn's objective.

    Args:
        matrix: dummy-coded design matrix.
        target: binary outcome of each row.
        weights: frequency weight of each row.
        C: inverse strength of the penalty, or None for no penalty.
        l1_ratio: share of the penalty that is L1 rather than L2.
        max_iter: largest number of solver iterations.

    Returns:
        The intercept, the dummy coefficients, and the number of solver
        iterations (`max_iter` for the elastic net, which does not report
        them).

    """
    exog = np.column_stack([np.ones(matrix.shape[0]), matrix.toarray()])
    glm = sm.GLM(
        target,
        exog,
        family = sm.families.Binomial(),
        freq_weights = weights)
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


def _level_values(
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
    *,
    base: np.ndarray,
    weights: np.ndarray,
    coefficients: np.ndarray,
    gradients: bool) -> tuple[np.ndarray, np.ndarray]:
    """Returns each level's average discrete change in class probabilities.

    The rows are handled in blocks so that the arrays of probabilities never
    hold more than `_MAX_BLOCK_CELLS` cells.

    Args:
        base: linear predictors of each distinct row (one column per modeled
            class) without the column's contribution.
        weights: number of raw rows that each distinct row stands for.
        coefficients: coefficient of each level (rows) for each modeled
            class (columns).
        gradients: whether to also return the effects' derivatives with
            respect to the coefficients, for the delta method.

    Returns:
        The effects, with one row per level and one column per modeled
        class, and their derivatives (levels by effect class by coefficient
        class), which are empty if `gradients` is False.

    """
    # Rows that share base values contribute the same terms, so they are
    # combined first. In a univariate model, every row shares one value.
    unique_base, inverse = np.unique(base, axis = 0, return_inverse = True)
    unique_weights = np.bincount(inverse.ravel(), weights = weights)
    n_levels, n_classes = coefficients.shape
    cells = n_levels * n_classes * (n_classes if gradients else 1)
    block_size = max(1, _MAX_BLOCK_CELLS // max(1, cells))
    totals = np.zeros((n_levels, n_classes))
    slopes = np.zeros((n_levels, n_classes, n_classes) if gradients else 0)
    for start in range(0, unique_base.shape[0], block_size):
        block = unique_base[start:start + block_size]
        block_weights = unique_weights[start:start + block_size]
        shifted = _class_probabilities(
            block[:, None, :] + coefficients[None, :, :])
        current = _class_probabilities(block)
        totals += np.einsum(
            'r,rlk->lk', block_weights, shifted - current[:, None, :])
        if gradients:
            outer = shifted[..., :, None] * shifted[..., None, :]
            diagonal = np.einsum('rlk,kj->rlkj', shifted, np.eye(n_classes))
            slopes += np.einsum('r,rlkj->lkj', block_weights, diagonal - outer)
    total_weight = weights.sum()
    return totals / total_weight, slopes / total_weight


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


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Returns the weighted mean of `values` over its first axis.

    Args:
        values: values to average.
        weights: weight of each value (or row of values).

    Returns:
        The weighted mean, or 0 if the weights sum to 0.

    """
    total = weights.sum()
    if total == 0:
        return np.zeros(values.shape[1:])
    mean: np.ndarray = np.tensordot(weights, values, axes = 1) / total
    return mean
