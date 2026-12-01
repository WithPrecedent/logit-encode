"""Base classes for encoders, following `category_encoders.utils`.

The classes mirror `category_encoders`' `BaseEncoder` and
`SupervisedTransformerMixin`: the same `cols`, `drop_invariant`,
`return_df`, `handle_missing`, and `handle_unknown` parameters, the same
split between a public `fit`/`transform` and the `_fit`/`_transform` that
each encoder implements, and the same convention that passing `y` to
`transform` marks the data as training data. Unlike `category_encoders`'
classes, they meet sklearn's estimator contract: `fit` does not change the
parameters, fitted attributes end with an underscore, inputs are validated
the way sklearn validates them, and the encoders pass
`sklearn.utils.estimator_checks.check_estimator`.

Contents:
    BaseEncoder: base class with the parameters and fitting logic that every
        encoder shares.
    OutputColumn: one column of an encoder's output and where it comes from.
    SupervisedTransformerMixin: mixin for encoders that need an outcome to
        fit and that transform training data with it.

"""

from __future__ import annotations

import abc
import dataclasses
import numbers
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils._tags import Tags
from sklearn.utils.validation import (
    _check_feature_names_in,
    check_is_fitted,
    validate_data,
)

_HANDLE_OPTIONS: tuple[str, ...] = ('error', 'return_nan', 'value')
# Inputs are tables, and a one-column target may arrive as a table.
_TABLE_DIMENSIONS: int = 2


@dataclasses.dataclass(frozen = True)
class OutputColumn:
    """One column of an encoder's output and where it comes from.

    Args:
        label: the column's label in the transformed DataFrame.
        sources: labels of the input columns it is made from (more than one
            for a column made from a combination of columns).
        suffix: text added after the input columns' names in
            `get_feature_names_out`, such as '_se'.
        encoded: whether the encoder makes the column (rather than passing
            an input column through).

    """

    label: Any
    sources: tuple[Any, ...]
    suffix: str = ''
    encoded: bool = True


class BaseEncoder(BaseEstimator, abc.ABC):
    """Base class with the parameters and fitting logic of every encoder.

    Attributes:
        cols_: the columns that were encoded.
        invariant_cols_: the encoded columns dropped by `drop_invariant`.
        n_features_in_: number of columns seen in fitting.
        feature_names_in_: names of the columns seen in fitting, if they
            were all strings.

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
        handle_unknown: Any = 'value') -> None:
        """Stores the parameters without validating them, as sklearn requires.

        Args:
            verbose: verbosity of the output. 0 for none.
            cols: columns to encode. If None, every object, string, categorical,
                and boolean column is encoded. If 'all', every column is
                encoded.
            drop_invariant: whether to drop encoded columns with no variance in
                the training data.
            return_df: whether `transform` returns a pandas DataFrame
                (otherwise, a numpy array).
            handle_missing: how to encode missing values: 'value', 'return_nan',
                'error', a number, or a callable, as in `category_encoders`.
            handle_unknown: how to encode categories not seen in fitting:
                'value', 'return_nan', 'error', a number, or a callable, as in
                `category_encoders`.

        """
        self.verbose = verbose
        self.cols = cols
        self.drop_invariant = drop_invariant
        self.return_df = return_df
        self.handle_missing = handle_missing
        self.handle_unknown = handle_unknown

    """ Required Methods """

    @abc.abstractmethod
    def _fit(self, X: pd.DataFrame, y: pd.Series | None) -> None:
        """Fits the encoder on validated data.

        Args:
            X: training data, with the columns in `cols_` to encode.
            y: training outcome, or None for unsupervised encoders.

        """

    @abc.abstractmethod
    def _encode(
        self,
        X: pd.DataFrame,
        y: pd.Series | None = None) -> pd.DataFrame:
        """Encodes the columns in `cols_` of validated data.

        Args:
            X: data to encode. It may be changed in place.
            y: outcome of `X` if `X` is training data, or None.

        Returns:
            `X` with the columns in `cols_` encoded.

        """

    def _output_columns(self) -> list[OutputColumn]:
        """Returns the columns of the encoder's output, in order.

        Encoders that make more than one column from an input column (or a
        column from several input columns) override this. By default, each
        input column gives one output column with the same label.

        Returns:
            The output columns.

        """
        encoded = set(self.cols_)
        return [
            OutputColumn(
                label = column,
                sources = (column,),
                encoded = column in encoded)
            for column in self._columns]

    """ Public Methods """

    def fit(self, X: Any, y: Any = None, **fit_params: Any) -> BaseEncoder:
        """Fits the encoder.

        Args:
            X: training data, as a DataFrame or a two-dimensional array.
            y: training outcome.
            **fit_params: unused; accepted for sklearn compatibility.

        Raises:
            ValueError: if the inputs are invalid.

        Returns:
            The fitted encoder.

        """
        y_series = self._validate_fit_target(y)
        X_frame = self._validate_input(X, reset = True)
        y_series = self._align_target(y_series, X_frame)
        self._validate_handle_strategies()
        self.cols_ = self._select_columns(X_frame)
        self._check_missing(X_frame)
        self._fit(X_frame, y_series)
        self._output_spec = self._output_columns()
        self.invariant_cols_: list[Any] = []
        if self.drop_invariant:
            encoded = self._encode(X_frame.copy())
            self.invariant_cols_ = [
                column.label for column in self._output_spec
                if column.encoded
                and len(pd.unique(encoded[column.label])) <= 1]
        return self

    def get_feature_names_out(
        self,
        input_features: Any = None) -> np.ndarray:
        """Returns the names of the transformed columns.

        Args:
            input_features: names of the input columns, or None to use
                `feature_names_in_` (or 'x0', 'x1', ... without them).

        Returns:
            The output column names, without the columns dropped by
            `drop_invariant`.

        """
        check_is_fitted(self, 'cols_')
        names = dict(zip(
            self._columns,
            _check_feature_names_in(self, input_features),
            strict = True))
        dropped = set(self.invariant_cols_)
        return np.asarray(
            ['|'.join(str(names[source]) for source in column.sources)
             + column.suffix
             for column in self._output_spec if column.label not in dropped],
            dtype = object)

    """ Private Methods """

    def _align_target(self, y: pd.Series, X: pd.DataFrame) -> pd.Series:
        """Checks that `y` matches `X` and gives it `X`'s index.

        Args:
            y: outcome.
            X: data that `y` belongs to.

        Raises:
            ValueError: if `y` and `X` have different numbers of rows.

        Returns:
            `y` with `X`'s index.

        """
        if len(y) != len(X):
            raise ValueError(
                'Found input variables with inconsistent numbers of samples: '
                f'[{len(X)}, {len(y)}]')
        return pd.Series(y.to_numpy(), index = X.index, name = y.name)

    def _check_missing(self, X: pd.DataFrame) -> None:
        """Raises an error for missing values if `handle_missing` is 'error'.

        Args:
            X: data to check.

        Raises:
            ValueError: if `handle_missing` is 'error' and a column to encode
                has missing values.

        """
        if (
                isinstance(self.handle_missing, str)
                and self.handle_missing == 'error'
                and X[self.cols_].isna().to_numpy().any()):
            raise ValueError('Columns to be encoded cannot contain null')

    def _finish(
        self,
        X: pd.DataFrame,
        override_return_df: bool = False) -> pd.DataFrame | np.ndarray:
        """Drops invariant columns and converts the output if needed.

        Args:
            X: encoded data.
            override_return_df: whether to return a DataFrame regardless of
                `return_df`.

        Returns:
            The encoded data as a DataFrame or numpy array.

        """
        if self.invariant_cols_:
            X = X.drop(columns = self.invariant_cols_)
        if self.return_df or override_return_df:
            return X
        return X.to_numpy()

    def _select_columns(self, X: pd.DataFrame) -> list[Any]:
        """Returns the columns to encode, from `cols` and `X`.

        Args:
            X: training data.

        Raises:
            ValueError: if `cols` names columns that `X` does not have.

        Returns:
            The columns to encode.

        """
        if self.cols is None:
            return X.select_dtypes(
                include = ['object', 'string', 'category', 'bool']
            ).columns.tolist()
        if isinstance(self.cols, str) and self.cols.lower() == 'all':
            return X.columns.tolist()
        if isinstance(self.cols, (str, numbers.Integral)):
            cols = [self.cols]
        else:
            cols = list(self.cols)
        missing = [col for col in cols if col not in X.columns]
        if missing:
            raise ValueError(
                f'X does not contain the columns listed in cols: {missing}')
        return cols

    def _validate_fit_target(self, y: Any) -> pd.Series:
        """Checks the training outcome.

        Args:
            y: training outcome.

        Raises:
            ValueError: if `y` is None, not one-dimensional, or has missing
                values.

        Returns:
            `y` as a pandas Series.

        """
        if y is None:
            raise ValueError(
                f'{type(self).__name__} requires y to be passed, but the '
                'target y is None.')
        return self._validate_target(y)

    def _validate_handle_strategies(self) -> None:
        """Checks `handle_missing` and `handle_unknown`.

        Raises:
            ValueError: if either is an unrecognized string or neither a
                string, a number, nor a callable.

        """
        for name in ('handle_missing', 'handle_unknown'):
            value = getattr(self, name)
            valid = (
                (isinstance(value, str) and value in _HANDLE_OPTIONS)
                or callable(value)
                or (isinstance(value, numbers.Real)
                    and not isinstance(value, bool)))
            if not valid:
                raise ValueError(
                    f'{name} must be one of {_HANDLE_OPTIONS}, a number, or '
                    f'a callable, not {value!r}')

    def _validate_input(self, X: Any, reset: bool) -> pd.DataFrame:
        """Checks `X` and converts it to a DataFrame.

        Arrays get integer column names, as in `category_encoders`. If the
        encoder was fit on a DataFrame and `X` is an array, the fitted column
        names are attached to it by position.

        Args:
            X: data, as a DataFrame, Series, or two-dimensional array.
            reset: whether `X` is training data (so its shape and names are
                stored) rather than data to transform (so they are checked).

        Raises:
            TypeError: if `X` is sparse.
            ValueError: if `X` is not two-dimensional, is empty, or has
                complex numbers.

        Returns:
            `X` as a DataFrame.

        """
        if sparse.issparse(X):
            raise TypeError(
                f'{type(self).__name__} does not support sparse input. '
                'Convert the data to a dense DataFrame or array.')
        if isinstance(X, pd.Series):
            frame = X.to_frame()
        elif isinstance(X, pd.DataFrame):
            frame = X.copy()
        else:
            array = np.asarray(X)
            if array.ndim != _TABLE_DIMENSIONS:
                raise ValueError(
                    f'Expected 2D array, got {array.ndim}D array instead. '
                    'Reshape your data either using array.reshape(-1, 1) if '
                    'your data has a single feature or array.reshape(1, -1) '
                    'if it contains a single sample.')
            frame = pd.DataFrame(array)
        if frame.shape[0] == 0 or frame.shape[1] == 0:
            kind = 'sample(s)' if frame.shape[0] == 0 else 'feature(s)'
            raise ValueError(
                f'Found array with 0 {kind} (shape={frame.shape}) while a '
                'minimum of 1 is required.')
        for dtype in frame.dtypes:
            if pd.api.types.is_complex_dtype(dtype):
                raise ValueError('Complex data not supported')
        validate_data(self, X = frame, reset = reset, skip_check_array = True)
        if reset:
            self._columns = frame.columns.tolist()
        elif not isinstance(X, (pd.DataFrame, pd.Series)):
            frame.columns = self._columns
        return frame

    def _validate_target(self, y: Any) -> pd.Series:
        """Checks an outcome and converts it to a Series.

        Args:
            y: outcome.

        Raises:
            ValueError: if `y` is not one-dimensional or has missing values.

        Returns:
            `y` as a pandas Series.

        """
        if isinstance(y, pd.DataFrame):
            if y.shape[1] != 1:
                raise ValueError('y must be one-dimensional')
            y = y.iloc[:, 0]
        if not isinstance(y, pd.Series):
            array = np.asarray(y)
            if array.ndim == _TABLE_DIMENSIONS and array.shape[1] == 1:
                array = array.ravel()
            if array.ndim != 1:
                raise ValueError('y must be one-dimensional')
            y = pd.Series(array)
        series = cast('pd.Series', y)
        if series.isna().any():
            raise ValueError(
                'The target column y must not contain missing values.')
        return series

    """ Dunder Methods """

    def __sklearn_tags__(self) -> Tags:
        """Returns the encoder's sklearn tags.

        Encoders accept strings, categories, and missing values (which are a
        category of their own), but not sparse data.

        Returns:
            The sklearn tags.

        """
        tags = cast('Tags', super().__sklearn_tags__())
        tags.input_tags.allow_nan = True
        tags.input_tags.categorical = True
        tags.input_tags.string = True
        tags.input_tags.sparse = False
        return tags


class SupervisedTransformerMixin(TransformerMixin):
    """Mixin for encoders that need an outcome to fit.

    As in `category_encoders`, passing `y` to `transform` marks the data as
    training data, which an encoder may encode differently (for example, by
    cross-fitting). `fit_transform` passes `y` on to `transform`.

    """

    """ Public Methods """

    def fit_transform(
        self,
        X: Any,
        y: Any = None,
        **fit_params: Any) -> pd.DataFrame | np.ndarray:
        """Fits the encoder and encodes the training data with its outcome.

        Args:
            X: training data.
            y: training outcome.
            **fit_params: passed to `fit`.

        Raises:
            ValueError: if `y` is None.

        Returns:
            The encoded training data.

        """
        if y is None:
            raise ValueError(
                f'{type(self).__name__} requires y to be passed, but the '
                'target y is None.')
        encoder = cast('BaseEncoder', self)
        encoder.fit(X, y, **fit_params)
        return self.transform(X, y)

    def transform(
        self,
        X: Any,
        y: Any = None,
        override_return_df: bool = False) -> pd.DataFrame | np.ndarray:
        """Encodes data.

        Args:
            X: data to encode.
            y: outcome of `X` if `X` is the training data, or None for new
                data.
            override_return_df: whether to return a DataFrame regardless of
                `return_df`.

        Returns:
            The encoded data.

        """
        # The mixin is only used with `BaseEncoder`, which has these methods.
        encoder = cast('BaseEncoder', self)
        check_is_fitted(encoder, 'cols_')
        X_frame = encoder._validate_input(X, reset = False)
        y_series = None
        if y is not None:
            y_series = encoder._align_target(
                encoder._validate_target(y),
                X_frame)
        encoder._check_missing(X_frame)
        if any(column.encoded for column in encoder._output_spec):
            X_frame = encoder._encode(X_frame, y_series)
        return encoder._finish(
            X_frame,
            override_return_df = override_return_df)

    """ Dunder Methods """

    def __sklearn_tags__(self) -> Tags:
        """Returns the tags of an encoder that needs an outcome.

        The output is float64 whatever the input type was, so the encoder
        does not preserve any dtype.

        Returns:
            The sklearn tags.

        """
        tags = cast('Tags', super().__sklearn_tags__())
        tags.target_tags.required = True
        if tags.transformer_tags is not None:
            tags.transformer_tags.preserves_dtype = []
        return tags
