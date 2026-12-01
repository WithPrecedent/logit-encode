"""Logit encoding of categorical features.

Contents:
    LogitEncoder: encodes categories with the coefficients, marginal effects,
        or log odds from a logit model of a binary outcome.

"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, cast

import category_encoders.utils as ce_utils
import numpy as np
import pandas as pd
from category_encoders.ordinal import OrdinalEncoder
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from . import _logit_models, utils

if TYPE_CHECKING:
    from sklearn.utils._tags import Tags

# A binary outcome has two classes, and cross-fitting needs two folds.
_N_CLASSES: int = 2
_MIN_FOLDS: int = 2


class LogitEncoder(utils.SupervisedTransformerMixin, utils.BaseEncoder):
    """Encodes categories with values from a logit model of a binary outcome.

    Each categorical column is dummy-coded and a logit model of the outcome
    is fit on the dummies. Each category is then replaced by one of three
    values from that model (see `encoding`):

    * 'coefficient': the level's coefficient, which is the log odds ratio of
      the outcome for that level against the column's reference level.
    * 'log_odds': the average log odds of the outcome when the column is set
      to that level. In a univariate model, it is the intercept plus the
      coefficient.
    * 'marginal_effect': the average change in the probability of the
      outcome from moving the column from the reference level to that level,
      holding the other columns as observed (a discrete change, since the
      level is a dummy).

    The model can be a separate logit for each column ('univariate') or one
    logit with every column's dummies ('joint'), whose values are adjusted
    for the other columns. Either sklearn or statsmodels can fit it. Both
    minimize the same penalized log loss, so they agree up to solver
    tolerances.

    Encoding training rows with a model fit on those same rows leaks the
    outcome into the features. So, like sklearn's `TargetEncoder`,
    `fit_transform` (and `transform` given `y`) cross-fits: each training
    row is encoded by a model fit on the other folds. `transform` without
    `y` uses the model fit on all of the training data. Set `cv` to None to
    turn cross-fitting off.

    `LogitEncoder` follows the `category_encoders` interface (the same
    `cols`, `drop_invariant`, `return_df`, `handle_missing`, and
    `handle_unknown` options, and a `mapping_` from each category to its
    value) and is a full sklearn transformer: it works in pipelines, column
    transformers, cross-validation, and grid searches, supports
    `set_output` and `get_feature_names_out`, and passes sklearn's
    `check_estimator`.

    `LogitEncoder` is not a dataclass because sklearn reads an estimator's
    parameters from its `__init__` signature and requires that `__init__`
    only store them.

    Attributes:
        mapping_: for each encoded column, a series from the ordinal code of
            each category to its encoded value, fit on all of the training
            data. The codes are in `ordinal_encoder_.category_mapping`.
        ordinal_encoder_: the fitted `category_encoders.OrdinalEncoder` that
            turns categories into ordinal codes.
        classes_: the two outcome values. The second is modeled as the
            outcome (y = 1).
        n_iter_: largest number of solver iterations that any of the models
            fit on all of the training data used.
        cols_: the columns that were encoded.
        invariant_cols_: the encoded columns dropped by `drop_invariant`.
        n_features_in_: number of columns seen in fitting.
        feature_names_in_: names of the columns seen in fitting, if they
            were all strings.

    Examples:
        >>> import pandas as pd
        >>> from logit_encode import LogitEncoder
        >>> X = pd.DataFrame({'color': ['red', 'blue', 'red', 'green'] * 25})
        >>> y = pd.Series([1, 0, 0, 1] * 25)
        >>> encoder = LogitEncoder(encoding = 'log_odds', cv = None)
        >>> encoded = encoder.fit_transform(X, y)
        >>> encoded['color'].round(2).abs().unique().tolist()
        [0.0, 2.29]

    """

    """ Initialization Methods """

    def __init__(
        self,
        *,
        verbose: int = 0,
        cols: list[Any] | str | None = None,
        drop_invariant: bool = False,
        return_df: bool = True,
        handle_missing: Any = 'value',
        handle_unknown: Any = 'value',
        encoding: _logit_models.Encoding = 'log_odds',
        model: _logit_models.Model = 'univariate',
        backend: _logit_models.Backend = 'sklearn',
        C: float | None = 1.0,
        l1_ratio: float = 0.0,
        cv: int | None = 5,
        reference: _logit_models.Reference = 'most_frequent',
        max_iter: int = 5000,
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None) -> None:
        """Stores the parameters without validating them, as sklearn requires.

        The parameters are checked when the encoder is fit.

        Args:
            verbose: verbosity of the output. 0 for none.
            cols: columns to encode. If None, every object, string, categorical,
                and boolean column is encoded. If 'all', every column is
                encoded.
            drop_invariant: whether to drop encoded columns with no variance.
            return_df: whether `transform` returns a pandas DataFrame
                (otherwise, a numpy array).
            handle_missing: how to encode missing values: 'value' (treat them as
                a category, or use the prior if none were seen in fitting),
                'return_nan', 'error', a number, or a callable as in
                `category_encoders`.
            handle_unknown: how to encode categories not seen in fitting:
                'value' (the prior), 'return_nan', 'error', a number, or a
                callable as in `category_encoders`. The prior is the column's
                average encoded value over the training rows.
            encoding: 'log_odds', 'coefficient', or 'marginal_effect'.
            model: 'univariate' (a logit model for each column) or 'joint' (one
                logit model with every column).
            backend: 'sklearn' or 'statsmodels'. statsmodels builds a dense
                design matrix, so sklearn is much faster for columns with many
                categories.
            C: inverse strength of the penalty on the coefficients, as in
                `sklearn.linear_model.LogisticRegression`. Smaller values shrink
                rare categories more toward the reference level. None fits an
                unpenalized model, whose coefficients for categories with only
                one outcome grow without bound.
            l1_ratio: share of the penalty that is L1 (lasso) rather than L2
                (ridge), from 0 to 1.
            cv: number of folds for cross-fitting the training rows, or None to
                encode them with the model fit on all of them.
            reference: how to choose each column's reference level, which has a
                coefficient of 0: 'most_frequent', 'first' (the first category
                seen), or None (no reference level, so every category gets a
                dummy and coefficients are relative to the intercept).
            max_iter: largest number of solver iterations.
            n_jobs: number of parallel jobs for fitting the univariate models
                and the cross-fitting folds, as in joblib. None means 1 unless
                in a `joblib.parallel_config` context.
            random_state: seed for shuffling the cross-fitting folds.

        """
        super().__init__(
            verbose = verbose,
            cols = cols,
            drop_invariant = drop_invariant,
            return_df = return_df,
            handle_missing = handle_missing,
            handle_unknown = handle_unknown)
        self.encoding = encoding
        self.model = model
        self.backend = backend
        self.C = C
        self.l1_ratio = l1_ratio
        self.cv = cv
        self.reference = reference
        self.max_iter = max_iter
        self.n_jobs = n_jobs
        self.random_state = random_state

    """ Required Methods """

    def _fit(self, X: pd.DataFrame, y: pd.Series | None) -> None:
        """Fits the logit model(s) on all of the training data.

        Args:
            X: validated training data.
            y: validated training outcome.

        Raises:
            ValueError: if a parameter is invalid or `y` does not have
                exactly two values.
            TypeError: if a column to encode has unhashable values.

        """
        self._validate_parameters()
        if y is None:
            raise ValueError('LogitEncoder requires y to be passed.')
        self.classes_ = np.unique(y.to_numpy())
        if self.classes_.size != _N_CLASSES:
            plural = '' if self.classes_.size == 1 else 'es'
            raise ValueError(
                'LogitEncoder needs a binary outcome with two classes, but y '
                f'has {self.classes_.size} class{plural}.')
        target = self._binarize(y)
        self.ordinal_encoder_ = OrdinalEncoder(
            verbose = self.verbose,
            cols = self.cols_,
            handle_unknown = 'value',
            handle_missing = 'value')
        try:
            self.ordinal_encoder_.fit(X)
        except TypeError as error:
            raise TypeError(
                'Each category must be hashable: the argument must be a '
                f'string or a number ({error}).') from error
        X_ordinal = self.ordinal_encoder_.transform(X)
        encodings = self._fit_encodings(
            codes = self._codes(X_ordinal),
            target = target)
        self.n_iter_ = encodings.n_iter
        self.mapping_: dict[Any, pd.Series] = {}
        # The ordinal encoder is fit, so it has a mapping for each column.
        category_mapping = cast(
            'list[dict[str, Any]]',
            self.ordinal_encoder_.category_mapping)
        for switch, values, prior in zip(
                category_mapping,
                encodings.mappings,
                encodings.priors,
                strict = True):
            self.mapping_[switch['col']] = cast(
                'pd.Series',
                ce_utils.finalize_encoding_mapping(
                    values,
                    switch['mapping'],
                    self.handle_unknown,
                    self.handle_missing,
                    prior))

    def _encode(
        self,
        X: pd.DataFrame,
        y: pd.Series | None = None) -> pd.DataFrame:
        """Encodes `X`, cross-fitting it if its outcome `y` is given.

        Args:
            X: validated data to encode.
            y: outcome of `X` if `X` is training data, or None.

        Raises:
            ValueError: if `handle_unknown` is 'error' and `X` has categories
                not seen in fitting.

        Returns:
            `X` with its categorical columns encoded.

        """
        X = self.ordinal_encoder_.transform(X)
        if (
                isinstance(self.handle_unknown, str)
                and self.handle_unknown == 'error'
                and X[self.cols_].isin([ce_utils.UNKNOWN_SENTINEL])
                .to_numpy().any()):
            raise ValueError('Unexpected categories found in dataframe')
        if y is not None and self.cv is not None:
            return self._cross_fit(X = X, y = y)
        for col in self.cols_:
            X[col] = X[col].map(self.mapping_[col]).astype(np.float64)
        return X

    """ Private Methods """

    def _binarize(self, y: pd.Series) -> np.ndarray:
        """Returns the outcome as 0 and 1, with 1 for the second class.

        Args:
            y: outcome with the values in `classes_`.

        Raises:
            ValueError: if `y` has values not in `classes_`.

        Returns:
            The outcome as integers 0 and 1.

        """
        values = y.to_numpy()
        if not np.isin(values, self.classes_).all():
            raise ValueError(
                f'y has values other than the fitted classes {self.classes_}')
        binary: np.ndarray = (values == self.classes_[1]).astype(np.int64)
        return binary

    def _codes(self, X_ordinal: pd.DataFrame) -> np.ndarray:
        """Returns the ordinal codes of the encoded columns.

        Args:
            X_ordinal: data transformed by `ordinal_encoder_`.

        Returns:
            Integer codes with one column per encoded column.

        """
        return X_ordinal[self.cols_].to_numpy(dtype = np.int64)

    def _cross_fit(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Encodes each row of `X` with a model fit on the other folds.

        Categories not in a fold's training rows get that fold's prior.
        Categories that `mapping_` encodes as missing (because of
        `handle_missing` or `handle_unknown`) stay missing. If the rarer
        outcome has fewer rows than two folds need, the rows are encoded with
        `mapping_` instead.

        Args:
            X: ordinal codes of the training data.
            y: outcome of the training data.

        Returns:
            `X` with its categorical columns cross-fit encoded.

        """
        codes = self._codes(X)
        target = self._binarize(y)
        n_splits = min(int(self.cv or 0), int(np.bincount(target).min()))
        if n_splits < _MIN_FOLDS:
            for col in self.cols_:
                X[col] = X[col].map(self.mapping_[col]).astype(np.float64)
            return X
        splitter = StratifiedKFold(
            n_splits = n_splits,
            shuffle = True,
            random_state = self.random_state)
        folds = list(splitter.split(codes, target))
        settings = self._settings()
        results = Parallel(n_jobs = self.n_jobs)(
            delayed(_encode_fold)(
                codes = codes,
                target = target,
                train = train,
                test = test,
                settings = settings)
            for train, test in folds)
        encoded = np.empty(codes.shape, dtype = np.float64)
        for (_, test), values in zip(folds, results, strict = True):
            encoded[test] = values
        for position, col in enumerate(self.cols_):
            missing = X[col].map(self.mapping_[col]).isna().to_numpy()
            column = encoded[:, position]
            column[missing] = np.nan
            X[col] = column
        return X

    def _fit_encodings(
        self,
        codes: np.ndarray,
        target: np.ndarray) -> _logit_models.LogitEncodings:
        """Fits the logit model(s), in parallel for univariate models.

        Args:
            codes: ordinal codes of the encoded columns.
            target: outcome as 0 and 1.

        Returns:
            The encodings for every encoded column.

        """
        settings = self._settings()
        if self.model != 'univariate' or codes.shape[1] < _N_CLASSES:
            return settings.fit(codes = codes, target = target)
        results = Parallel(n_jobs = self.n_jobs)(
            delayed(settings.fit)(codes = codes[:, [column]], target = target)
            for column in range(codes.shape[1]))
        return _logit_models.LogitEncodings(
            mappings = [result.mappings[0] for result in results],
            priors = [result.priors[0] for result in results],
            n_iter = max(result.n_iter for result in results))

    def _settings(self) -> _ModelSettings:
        """Returns the encoder's model settings.

        Returns:
            The settings that `_logit_models.fit_encodings` needs.

        """
        return _ModelSettings(
            encoding = self.encoding,
            model = self.model,
            backend = self.backend,
            C = self.C,
            l1_ratio = self.l1_ratio,
            reference = self.reference,
            max_iter = self.max_iter)

    def _validate_parameters(self) -> None:
        """Checks the encoder's logit-specific parameters.

        Raises:
            ValueError: if a parameter has an invalid value.

        """
        choices: dict[str, tuple[str | None, ...]] = {
            'encoding': _logit_models.ENCODINGS,
            'model': _logit_models.MODELS,
            'backend': _logit_models.BACKENDS,
            'reference': _logit_models.REFERENCES}
        for name, options in choices.items():
            if getattr(self, name) not in options:
                raise ValueError(
                    f'{name} must be one of {options}, not '
                    f'{getattr(self, name)!r}')
        if self.C is not None and not self.C > 0:
            raise ValueError(f'C must be positive or None, not {self.C!r}')
        if not 0 <= self.l1_ratio <= 1:
            raise ValueError(
                f'l1_ratio must be from 0 to 1, not {self.l1_ratio!r}')
        if self.cv is not None and (
                isinstance(self.cv, bool)
                or not isinstance(self.cv, (int, np.integer))
                or self.cv < _MIN_FOLDS):
            raise ValueError(
                f'cv must be an integer of at least 2 or None, not '
                f'{self.cv!r}')
        if (
                isinstance(self.max_iter, bool)
                or not isinstance(self.max_iter, (int, np.integer))
                or self.max_iter < 1):
            raise ValueError(
                f'max_iter must be a positive integer, not {self.max_iter!r}')

    """ Dunder Methods """

    def __sklearn_tags__(self) -> Tags:
        """Returns the encoder's sklearn tags, which need a binary outcome.

        Returns:
            The sklearn tags.

        """
        return utils.binary_target_tags(super().__sklearn_tags__())


@dataclasses.dataclass(frozen = True)
class _ModelSettings:
    """Settings for fitting the logit model(s) and choosing the encoding.

    A small frozen dataclass is sent to parallel jobs instead of the encoder
    so that the jobs do not copy the encoder's fitted state.

    Args:
        encoding: one of `_logit_models.ENCODINGS`.
        model: one of `_logit_models.MODELS`.
        backend: one of `_logit_models.BACKENDS`.
        C: inverse strength of the penalty, or None for no penalty.
        l1_ratio: share of the penalty that is L1 rather than L2.
        reference: one of `_logit_models.REFERENCES`.
        max_iter: largest number of solver iterations.

    """

    encoding: _logit_models.Encoding
    model: _logit_models.Model
    backend: _logit_models.Backend
    C: float | None
    l1_ratio: float
    reference: _logit_models.Reference
    max_iter: int

    """ Public Methods """

    def fit(
        self,
        codes: np.ndarray,
        target: np.ndarray) -> _logit_models.LogitEncodings:
        """Fits the logit model(s) on `codes` and `target`.

        Args:
            codes: ordinal codes with one column per encoded column.
            target: outcome as 0 and 1.

        Returns:
            The encodings for every column of `codes`.

        """
        return _logit_models.fit_encodings(
            codes = codes,
            target = target,
            encoding = self.encoding,
            model = self.model,
            backend = self.backend,
            C = self.C,
            l1_ratio = self.l1_ratio,
            reference = self.reference,
            max_iter = self.max_iter)


def _encode_fold(
    codes: np.ndarray,
    target: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    settings: _ModelSettings) -> np.ndarray:
    """Encodes one fold's rows with a model fit on the other folds.

    Args:
        codes: ordinal codes of every training row.
        target: outcome of every training row as 0 and 1.
        train: indices of the rows to fit the model on.
        test: indices of the rows to encode.
        settings: model settings.

    Returns:
        Encoded values of the `test` rows, with one column per column of
        `codes`. Categories not in the `train` rows get the prior.

    """
    encodings = settings.fit(codes = codes[train], target = target[train])
    encoded = np.empty((test.size, codes.shape[1]), dtype = np.float64)
    for column, (mapping, prior) in enumerate(
            zip(encodings.mappings, encodings.priors, strict = True)):
        locations = mapping.index.get_indexer(codes[test, column])
        values = mapping.to_numpy()[np.maximum(locations, 0)]
        encoded[:, column] = np.where(locations >= 0, values, prior)
    return encoded
