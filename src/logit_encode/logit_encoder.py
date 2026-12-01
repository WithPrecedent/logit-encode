"""Logit encoding of categorical features.

Contents:
    LogitEncoder: encodes categories with the coefficients, marginal effects,
        or log odds from a logit model of a categorical outcome.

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
    from collections.abc import Hashable

# Cross-fitting needs two folds, an outcome needs two classes, and an
# interaction needs two columns.
_MIN_FOLDS: int = 2
_MIN_CLASSES: int = 2
_MIN_MEMBERS: int = 2


class LogitEncoder(utils.SupervisedTransformerMixin, utils.BaseEncoder):
    """Encodes categories with values from a logit model of the outcome.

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

    The model can be one logit with every column's dummies ('joint', the
    default), whose values are adjusted for the other columns, or a separate
    logit for each column ('univariate'). Either sklearn or statsmodels can
    fit it. Both minimize the same penalized log loss, so they agree up to
    solver tolerances.

    An outcome with more than two classes is modeled with a logit for each
    class against a reference class (the most frequent class), so each
    categorical column becomes one column per other class, named
    '<column>_<class>'. With two classes, the first (in sorted order) is the
    reference class and each column stays one column.

    `interactions` adds a column for each listed combination of columns,
    encoded like any other categorical column, and `return_uncertainty` adds
    each value's standard error ('<column>_se') and each category's number
    of training rows ('<column>_count'), so that a model can trust the
    values of rare categories less.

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
        mapping_: for each encoded column (including interactions), the
            encoded value of each category's ordinal code, fit on all of the
            training data: a series for a binary outcome, or a DataFrame
            with a column per modeled class. The codes are in
            `ordinal_encoder_.category_mapping`.
        error_mapping_: the standard errors of `mapping_`'s values, if
            `return_uncertainty` is True.
        count_mapping_: for each encoded column, the number of training rows
            with each category's ordinal code, if `return_uncertainty` is
            True.
        ordinal_encoder_: the fitted `category_encoders.OrdinalEncoder` that
            turns categories into ordinal codes.
        classes_: the outcome's classes, in sorted order.
        reference_class_: the class that the others are compared with.
        modeled_classes_: the other classes, which each get a column.
        interaction_cols_: the names of the interaction columns.
        n_iter_: largest number of solver iterations that any of the models
            fit on all of the training data used.
        cols_: the columns that were encoded (besides interactions).
        invariant_cols_: the output columns dropped by `drop_invariant`.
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
        model: _logit_models.Model = 'joint',
        backend: _logit_models.Backend = 'sklearn',
        C: float | None = 1.0,
        l1_ratio: float = 0.0,
        cv: int | None = 5,
        reference: _logit_models.Reference = 'most_frequent',
        interactions: list[tuple[Any, ...]] | None = None,
        return_uncertainty: bool = False,
        max_iter: int = 5000,
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None) -> None:
        """Stores the parameters without validating them, as sklearn requires.

        The parameters are checked when the encoder is fit.

        Args:
            verbose: verbosity of the output. 0 for none.
            cols: columns to encode. If None, every object, string,
                categorical, and boolean column is encoded. If 'all', every
                column is encoded.
            drop_invariant: whether to drop encoded columns with no variance.
            return_df: whether `transform` returns a pandas DataFrame
                (otherwise, a numpy array).
            handle_missing: how to encode missing values: 'value' (treat them
                as a category, or use the prior if none were seen in
                fitting), 'return_nan', 'error', a number, or a callable as
                in `category_encoders`.
            handle_unknown: how to encode categories not seen in fitting:
                'value' (the prior), 'return_nan', 'error', a number, or a
                callable as in `category_encoders`. The prior is the column's
                average encoded value over the training rows.
            encoding: 'log_odds', 'coefficient', or 'marginal_effect'.
            model: 'joint' (one logit model with every column) or
                'univariate' (a logit model for each column).
            backend: 'sklearn' or 'statsmodels'. statsmodels builds a dense
                design matrix, so sklearn is much faster for columns with
                many categories.
            C: inverse strength of the penalty on the coefficients, as in
                `sklearn.linear_model.LogisticRegression`. Smaller values
                shrink rare categories more toward the reference level. None
                fits an unpenalized model, whose coefficients for categories
                with only one outcome grow without bound.
            l1_ratio: share of the penalty that is L1 (lasso) rather than L2
                (ridge), from 0 to 1.
            cv: number of folds for cross-fitting the training rows, or None
                to encode them with the model fit on all of them.
            reference: how to choose each column's reference level, which has
                a coefficient of 0: 'most_frequent', 'first' (the first
                category seen), or None (no reference level, so every
                category gets a dummy and coefficients are relative to the
                intercept).
            interactions: combinations of columns (any columns of X) to
                encode as one more categorical column each, such as
                [('state', 'county')]. Each is named by joining its columns'
                names with '|', and a row with a missing value in any of
                them has a missing value in the combination.
            return_uncertainty: whether to add each encoded value's standard
                error ('<column>_se') and each category's number of training
                rows ('<column>_count'). The standard errors are exact (up to
                the L1 part of the penalty) for univariate models and ignore
                the information that columns share in joint models.
            max_iter: largest number of solver iterations.
            n_jobs: number of parallel jobs for fitting the univariate models
                and the cross-fitting folds, as in joblib. None means 1
                unless in a `joblib.parallel_config` context.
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
        self.interactions = interactions
        self.return_uncertainty = return_uncertainty
        self.max_iter = max_iter
        self.n_jobs = n_jobs
        self.random_state = random_state

    """ Required Methods """

    def _fit(self, X: pd.DataFrame, y: pd.Series | None) -> None:
        """Fits the logit models on all of the training data.

        Args:
            X: validated training data.
            y: validated training outcome.

        Raises:
            ValueError: if a parameter is invalid or `y` has fewer than two
                classes.
            TypeError: if a column to encode has unhashable values.

        """
        self._validate_parameters()
        if y is None:
            raise ValueError('LogitEncoder requires y to be passed.')
        self._set_classes(y)
        target = self._class_indices(y)
        self.interaction_cols_ = self._interaction_names(X)
        X = self._add_interactions(X)
        self.ordinal_encoder_ = OrdinalEncoder(
            verbose = self.verbose,
            cols = self._encoded_columns,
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
        self._store_mappings(encodings)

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
                not seen in fitting, or if `handle_missing` is 'error' and an
                interaction is missing.

        Returns:
            The encoded data, with the columns of `_output_columns`.

        """
        X = self._add_interactions(X)
        if (
                self.interaction_cols_
                and isinstance(self.handle_missing, str)
                and self.handle_missing == 'error'
                and X[self.interaction_cols_].isna().to_numpy().any()):
            raise ValueError('Columns to be encoded cannot contain null')
        X_ordinal = self.ordinal_encoder_.transform(X)
        codes = self._codes(X_ordinal)
        if (
                isinstance(self.handle_unknown, str)
                and self.handle_unknown == 'error'
                and (codes == ce_utils.UNKNOWN_SENTINEL).any()):
            raise ValueError('Unexpected categories found in dataframe')
        if y is not None and self.cv is not None:
            values, errors = self._cross_fit(codes = codes, y = y)
        else:
            values, errors = self._look_up(codes)
        encoded: dict[Hashable, Any] = {}
        positions = {
            column: index
            for index, column in enumerate(self._encoded_columns)}
        for output in self._output_spec:
            if not output.encoded:
                encoded[output.label] = X[output.label].to_numpy()
                continue
            name = self._source_name(output.sources)
            position = positions[name]
            kind, k = self._kind(output.suffix)
            if kind == 'count':
                counts = self._counts[name]
                encoded[output.label] = counts.reindex(
                    codes[:, position]).fillna(0.0).to_numpy()
            elif kind == 'se':
                encoded[output.label] = errors[:, position, k]
            else:
                encoded[output.label] = values[:, position, k]
        return pd.DataFrame(encoded, index = X.index)

    def _output_columns(self) -> list[utils.OutputColumn]:
        """Returns the encoder's output columns, in order.

        Each encoded column is replaced, in place, by its value columns (one
        per modeled class), then its standard error columns and count column
        if `return_uncertainty` is True. Interaction columns follow the input
        columns.

        Returns:
            The output columns.

        """
        encoded = set(self.cols_)
        columns: list[utils.OutputColumn] = []
        for column in self._columns:
            if column in encoded:
                columns.extend(self._encoded_outputs(column, (column,)))
            else:
                columns.append(utils.OutputColumn(
                    label = column,
                    sources = (column,),
                    encoded = False))
        for name, members in zip(
                self.interaction_cols_,
                self.interactions or [],
                strict = True):
            columns.extend(self._encoded_outputs(name, tuple(members)))
        return columns

    """ Private Methods """

    def _add_interactions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Adds the interaction columns to `X`.

        Args:
            X: validated data.

        Returns:
            `X` with a column for each interaction: its members' values,
            as text joined by '|', or missing if any member is missing.

        """
        if not self.interactions:
            return X
        X = X.copy()
        for name, members in zip(
                self.interaction_cols_,
                self.interactions,
                strict = True):
            parts = [X[member] for member in members]
            missing = np.logical_or.reduce(
                [part.isna().to_numpy() for part in parts])
            joined = parts[0].astype(str)
            for part in parts[1:]:
                joined = joined + '|' + part.astype(str)
            values = joined.to_numpy(dtype = object, copy = True)
            values[missing] = np.nan
            X[name] = values
        return X

    def _class_indices(self, y: pd.Series) -> np.ndarray:
        """Returns each outcome's index in `classes_`.

        Args:
            y: outcome with the values in `classes_`.

        Raises:
            ValueError: if `y` has values not in `classes_`.

        Returns:
            The index of each row's class.

        """
        values = y.to_numpy()
        if not np.isin(values, self.classes_).all():
            raise ValueError(
                f'y has values other than the fitted classes {self.classes_}')
        indices: np.ndarray = np.searchsorted(self.classes_, values)
        return indices

    def _codes(self, X_ordinal: pd.DataFrame) -> np.ndarray:
        """Returns the ordinal codes of the encoded columns.

        Args:
            X_ordinal: data transformed by `ordinal_encoder_`.

        Returns:
            Integer codes with one column per encoded column.

        """
        return X_ordinal[self._encoded_columns].to_numpy(dtype = np.int64)

    def _cross_fit(
        self,
        codes: np.ndarray,
        y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """Encodes each row with a model fit on the other folds.

        Categories not in a fold's training rows get that fold's prior.
        Categories that `mapping_` encodes as missing (because of
        `handle_missing` or `handle_unknown`) stay missing. If the rarest
        class has fewer rows than two folds need, the rows are encoded with
        the model fit on all of the training data instead.

        Args:
            codes: ordinal codes of the training data's encoded columns.
            y: outcome of the training data.

        Returns:
            The values and standard errors (NaN unless `return_uncertainty`
            is True), each with one row per row of `codes`, one column per
            encoded column, and one layer per modeled class.

        """
        target = self._class_indices(y)
        smallest = int(np.bincount(target, minlength = self.classes_.size)
                       .min())
        n_splits = min(int(self.cv or 0), smallest)
        if n_splits < _MIN_FOLDS:
            return self._look_up(codes)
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
        shape = (*codes.shape, self.modeled_classes_.size)
        values = np.empty(shape)
        errors = np.empty(shape)
        for (_, test), (fold_values, fold_errors) in zip(
                folds, results, strict = True):
            values[test] = fold_values
            errors[test] = fold_errors
        full_values, _ = self._look_up(codes)
        missing = np.isnan(full_values)
        values[missing] = np.nan
        errors[missing] = np.nan
        return values, errors

    def _encoded_outputs(
        self,
        label: Any,
        sources: tuple[Any, ...]) -> list[utils.OutputColumn]:
        """Returns the output columns of one encoded column.

        Args:
            label: the encoded column's label.
            sources: the input columns it is made from.

        Returns:
            Its value columns, then (if `return_uncertainty` is True) its
            standard error columns and count column.

        """
        if self.modeled_classes_.size == 1:
            class_suffixes = ['']
        else:
            class_suffixes = [f'_{name}' for name in self.modeled_classes_]
        suffixes = list(class_suffixes)
        if self.return_uncertainty:
            suffixes += [f'{suffix}_se' for suffix in class_suffixes]
            suffixes.append('_count')
        return [
            utils.OutputColumn(
                label = label if suffix == '' else f'{label}{suffix}',
                sources = sources,
                suffix = suffix)
            for suffix in suffixes]

    def _fit_encodings(
        self,
        codes: np.ndarray,
        target: np.ndarray) -> _logit_models.LogitEncodings:
        """Fits the logit models, in parallel for univariate models.

        Args:
            codes: ordinal codes of the encoded columns.
            target: index of each row's class.

        Returns:
            The encodings of every encoded column.

        """
        settings = self._settings()
        if self.model != 'univariate' or codes.shape[1] < _MIN_MEMBERS:
            return settings.fit(codes = codes, target = target)
        results = Parallel(n_jobs = self.n_jobs)(
            delayed(settings.fit)(codes = codes[:, [column]], target = target)
            for column in range(codes.shape[1]))
        return _logit_models.LogitEncodings(
            columns = [result.columns[0] for result in results],
            n_iter = max(result.n_iter for result in results))

    def _interaction_names(self, X: pd.DataFrame) -> list[str]:
        """Checks `interactions` and returns the interaction columns' names.

        Args:
            X: validated training data.

        Raises:
            ValueError: if an interaction is not a sequence of at least two
                columns of `X`, or its name is already a column of `X`.

        Returns:
            The name of each interaction: its columns' names joined by '|'.

        """
        if not self.interactions:
            return []
        names = []
        for members in self.interactions:
            if (
                    isinstance(members, str)
                    or not hasattr(members, '__len__')
                    or len(members) < _MIN_MEMBERS):
                raise ValueError(
                    'Each interaction must be a sequence of at least two '
                    f'columns, not {members!r}')
            missing = [member for member in members if member not in X]
            if missing:
                raise ValueError(
                    f'X does not contain the interaction columns {missing}')
            name = '|'.join(str(member) for member in members)
            if name in X.columns or name in names:
                raise ValueError(
                    f'The interaction name {name!r} is already a column')
            names.append(name)
        return names

    def _kind(self, suffix: str) -> tuple[str, int]:
        """Returns what an output column holds, from its suffix.

        Args:
            suffix: the output column's suffix.

        Returns:
            'value', 'se', or 'count', and the index of the modeled class
            (0 for counts).

        """
        if suffix == '_count':
            return 'count', 0
        kind = 'value'
        if suffix.endswith('_se'):
            kind = 'se'
            suffix = suffix[:-len('_se')]
        if self.modeled_classes_.size == 1:
            return kind, 0
        names = [f'_{name}' for name in self.modeled_classes_]
        return kind, names.index(suffix)

    def _look_up(self, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Encodes ordinal codes with the model fit on all of the data.

        Args:
            codes: ordinal codes of the encoded columns.

        Returns:
            The values and standard errors (NaN unless `return_uncertainty`
            is True), each with one row per row of `codes`, one column per
            encoded column, and one layer per modeled class.

        """
        shape = (*codes.shape, self.modeled_classes_.size)
        values = np.full(shape, np.nan)
        errors = np.full(shape, np.nan)
        for position, column in enumerate(self._encoded_columns):
            frame = self._values[column]
            locations = frame.index.get_indexer(pd.Index(codes[:, position]))
            found = locations >= 0
            values[found, position] = frame.to_numpy()[locations[found]]
            error_frame = self._errors.get(column)
            if error_frame is not None:
                errors[found, position] = error_frame.to_numpy()[
                    locations[found]]
        return values, errors

    def _set_classes(self, y: pd.Series) -> None:
        """Stores the outcome's classes and chooses the reference class.

        Args:
            y: training outcome.

        Raises:
            ValueError: if `y` has fewer than two classes.

        """
        self.classes_ = np.unique(y.to_numpy())
        if self.classes_.size < _MIN_CLASSES:
            plural = '' if self.classes_.size == 1 else 'es'
            raise ValueError(
                'LogitEncoder needs an outcome with at least two classes, '
                f'but y has {self.classes_.size} class{plural}.')
        if self.classes_.size == _MIN_CLASSES:
            reference = 0
        else:
            counts = pd.Series(y.to_numpy()).value_counts()
            reference = int(np.searchsorted(
                self.classes_,
                counts[counts == counts.max()].index.min()))
        self._reference_index = reference
        self.reference_class_ = self.classes_[reference]
        self.modeled_classes_ = np.delete(self.classes_, reference)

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
            max_iter = self.max_iter,
            reference_class = self._reference_index,
            uncertainty = bool(self.return_uncertainty))

    def _source_name(self, sources: tuple[Any, ...]) -> Any:
        """Returns the encoded column that an output column comes from.

        Args:
            sources: the output column's input columns.

        Returns:
            The input column, or the interaction's name for several.

        """
        if len(sources) == 1:
            return sources[0]
        return '|'.join(str(source) for source in sources)

    def _store_mappings(self, encodings: _logit_models.LogitEncodings) -> None:
        """Stores the fitted encodings, with missing and unknown categories.

        Args:
            encodings: encodings fit on all of the training data.

        """
        category_mapping = cast(
            'list[dict[str, Any]]',
            self.ordinal_encoder_.category_mapping)
        self._values: dict[Any, pd.DataFrame] = {}
        self._errors: dict[Any, pd.DataFrame | None] = {}
        self._counts: dict[Any, pd.Series] = {}
        self.mapping_: dict[Any, pd.Series | pd.DataFrame] = {}
        if self.return_uncertainty:
            self.error_mapping_: dict[Any, pd.Series | pd.DataFrame] = {}
            self.count_mapping_: dict[Any, pd.Series] = {}
        for switch, column in zip(
                category_mapping,
                encodings.columns,
                strict = True):
            name = switch['col']
            ordinal = switch['mapping']
            values = cast('pd.DataFrame', ce_utils.finalize_encoding_mapping(
                column.estimates.copy(),
                ordinal,
                self.handle_unknown,
                self.handle_missing,
                cast('Any', column.prior)))
            self._values[name] = values
            self.mapping_[name] = self._public(values)
            sentinels = [
                sentinel
                for sentinel in (
                    ce_utils.UNKNOWN_SENTINEL,
                    ce_utils.MISSING_SENTINEL)
                if sentinel not in column.counts.index]
            counts = pd.concat(
                [column.counts, pd.Series(0.0, index = sentinels)])
            self._counts[name] = counts
            errors = None
            if column.errors is not None and column.prior_error is not None:
                errors = self._finalize_errors(
                    errors = column.errors.copy(),
                    ordinal = ordinal,
                    prior_error = column.prior_error)
                self.error_mapping_[name] = self._public(errors)
                self.count_mapping_[name] = counts
            self._errors[name] = errors

    def _finalize_errors(
        self,
        errors: pd.DataFrame,
        ordinal: pd.Series,
        prior_error: np.ndarray) -> pd.DataFrame:
        """Adds the standard errors of missing and unknown categories.

        Args:
            errors: standard errors of the categories seen in fitting.
            ordinal: the column's mapping from categories to ordinal codes.
            prior_error: standard error of a category with no rows.

        Returns:
            `errors` with rows for unknown and unseen missing categories: the
            prior's error where they get the prior, and NaN otherwise.

        """
        unknown = prior_error if self.handle_unknown == 'value' else np.nan
        errors.loc[ce_utils.UNKNOWN_SENTINEL] = unknown
        missing = prior_error if self.handle_missing == 'value' else np.nan
        errors.loc[ce_utils.MISSING_SENTINEL] = missing
        if self.handle_missing == 'return_nan':
            nan_codes = ordinal[ordinal.index.isna()]
            errors.loc[nan_codes.to_numpy()] = np.nan
        return errors

    def _public(self, frame: pd.DataFrame) -> pd.Series | pd.DataFrame:
        """Returns a mapping in its public form.

        Args:
            frame: values with one column per modeled class.

        Returns:
            A series for a binary outcome, or a DataFrame whose columns are
            the modeled classes.

        """
        if self.modeled_classes_.size == 1:
            return frame.iloc[:, 0].rename(None)
        public = frame.copy()
        public.columns = list(self.modeled_classes_)
        return public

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

    """ Properties """

    @property
    def _encoded_columns(self) -> list[Any]:
        """Returns every column that is encoded, including interactions.

        Returns:
            `cols_` followed by `interaction_cols_`.

        """
        return [*self.cols_, *self.interaction_cols_]


@dataclasses.dataclass(frozen = True)
class _ModelSettings:
    """Settings for fitting the logit models and choosing the encoding.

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
        reference_class: index of the reference class.
        uncertainty: whether to compute standard errors.

    """

    encoding: _logit_models.Encoding
    model: _logit_models.Model
    backend: _logit_models.Backend
    C: float | None
    l1_ratio: float
    reference: _logit_models.Reference
    max_iter: int
    reference_class: int
    uncertainty: bool

    """ Public Methods """

    def fit(
        self,
        codes: np.ndarray,
        target: np.ndarray) -> _logit_models.LogitEncodings:
        """Fits the logit models on `codes` and `target`.

        Args:
            codes: ordinal codes with one column per encoded column.
            target: index of each row's class.

        Returns:
            The encodings of every column of `codes`.

        """
        return _logit_models.fit_encodings(
            codes = codes,
            target = target,
            reference_class = self.reference_class,
            encoding = self.encoding,
            model = self.model,
            backend = self.backend,
            C = self.C,
            l1_ratio = self.l1_ratio,
            reference = self.reference,
            max_iter = self.max_iter,
            uncertainty = self.uncertainty)


def _encode_fold(
    *,
    codes: np.ndarray,
    target: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    settings: _ModelSettings) -> tuple[np.ndarray, np.ndarray]:
    """Encodes one fold's rows with a model fit on the other folds.

    Args:
        codes: ordinal codes of every training row.
        target: index of every training row's class.
        train: indices of the rows to fit the model on.
        test: indices of the rows to encode.
        settings: model settings.

    Returns:
        The values and standard errors (NaN if they were not computed) of the
        `test` rows, with one column per column of `codes` and one layer per
        modeled class. Categories not in the `train` rows get the prior.

    """
    encodings = settings.fit(codes = codes[train], target = target[train])
    n_classes = encodings.columns[0].prior.size if encodings.columns else 0
    shape = (test.size, codes.shape[1], n_classes)
    values = np.empty(shape)
    errors = np.full(shape, np.nan)
    for position, column in enumerate(encodings.columns):
        locations = column.estimates.index.get_indexer(
            pd.Index(codes[test, position]))
        found = locations >= 0
        values[:, position] = column.prior
        values[found, position] = column.estimates.to_numpy()[
            locations[found]]
        if column.errors is not None and column.prior_error is not None:
            errors[:, position] = column.prior_error
            errors[found, position] = column.errors.to_numpy()[
                locations[found]]
    return values, errors
