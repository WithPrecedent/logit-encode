"""Logit encoding of categorical features.

Contents:
    LogitEncoder: encodes categories with the coefficients, marginal effects,
        or log odds from a logit model of a categorical outcome.

"""

from __future__ import annotations

import dataclasses
import numbers
import warnings
from typing import TYPE_CHECKING, Any, cast

import category_encoders.utils as ce_utils
import numpy as np
import pandas as pd
from category_encoders.ordinal import OrdinalEncoder
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import check_is_fitted

from . import _logit_models, utils

if TYPE_CHECKING:
    from collections.abc import Hashable

# Cross-fitting needs two folds, an outcome needs two classes, and an
# interaction or composite column needs two columns.
_MIN_FOLDS: int = 2
_MIN_CLASSES: int = 2
_MIN_MEMBERS: int = 2
# Labels of the rows that `get_mapping` adds for categories not seen in
# fitting and for missing values when none were seen in fitting.
_UNKNOWN_LABEL: str = '<unknown>'
_MISSING_LABEL: str = '<missing>'
# Tolerances for matching encoded values to categories in
# `inverse_transform`, loose enough for a round trip through float32.
_MATCH_RTOL: float = 1e-6
_MATCH_ATOL: float = 1e-9
# Largest number of comparisons in one block of `inverse_transform`.
_MAX_BLOCK_CELLS: int = 4_000_000
_COMBINE_OPTIONS: tuple[Any, ...] = (None, True, False, 'force')


@dataclasses.dataclass(frozen = True)
class _Group:
    """A combination of columns that is encoded as one more column.

    Args:
        name: the combined column's name: its members' names joined by '|'.
        members: the columns it is made from.
        composite: whether it comes from `composite_cols` (whose members are
            dropped from the output unless `keep_components` is True) rather
            than from `interactions` (whose members are kept).

    """

    name: str
    members: tuple[Any, ...]
    composite: bool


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

    `LogitEncoder` is a drop-in replacement for the supervised
    `category_encoders` encoders: it takes the same parameters (`cols`,
    `drop_invariant`, `return_df`, `handle_missing`, `handle_unknown`,
    `min_group_size`, `min_group_name`, `combine_min_nan_groups`,
    `composite_cols`, and `keep_components`, in the same order as
    `TargetEncoder`'s), has the same `mapping`, `ordinal_encoder`,
    `invariant_cols`, and `feature_names_out_` attributes and
    `get_feature_names_out` and `get_feature_names_in` methods, and passes
    extra DataFrame columns through `transform`. It is also a full sklearn
    transformer: it works in pipelines, column transformers,
    cross-validation, and grid searches, supports `set_output`, and passes
    sklearn's `check_estimator`. The one difference is that `cols` keeps the
    value it was given; the columns that were encoded are in `cols_`.

    `LogitEncoder` is not a dataclass because sklearn reads an estimator's
    parameters from its `__init__` signature and requires that `__init__`
    only store them.

    Attributes:
        mapping_: for each encoded column (including interactions and
            composite columns), the encoded value of each category's ordinal
            code, fit on all of the training data: a series for a binary
            outcome, or a DataFrame with a column per modeled class. The
            codes are in `ordinal_encoder_.category_mapping`. `get_mapping`
            gives the same values by category.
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
        composite_members_: for each composite column, its member columns.
        min_group_lumping_: for each column with categories lumped together
            by `min_group_size`, the group that each lumped category joined.
        n_iter_: largest number of solver iterations that any of the models
            fit on all of the training data used.
        cols_: the input columns that were encoded on their own.
        invariant_cols_: the output columns dropped by `drop_invariant`.
        feature_names_out_: names of the output columns.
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
        >>> table = encoder.get_mapping('color').round(2) + 0.0
        >>> table  # doctest: +NORMALIZE_WHITESPACE
                   color
        category
        red         0.00
        blue       -2.29
        green       2.29
        <missing>   0.00
        <unknown>   0.00
        >>> recovered = encoder.inverse_transform(encoder.transform(X))
        >>> recovered['color'][:4].tolist()
        ['red', 'blue', 'red', 'green']

    """

    """ Initialization Methods """

    def __init__(  # noqa: PLR0917
        self,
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
        random_state: int | np.random.RandomState | None = None,
        min_group_size: float | None = None,
        min_group_name: str | None = None,
        combine_min_nan_groups: bool | str | None = None,
        composite_cols: list[tuple[Any, ...]] | None = None,
        keep_components: bool = False) -> None:
        """Stores the parameters without validating them, as sklearn requires.

        The parameters are checked when the encoder is fit. They can be
        passed by position, in the same order as `category_encoders`'
        `TargetEncoder` for the parameters the two share.

        Args:
            verbose: verbosity of the output. 0 for none.
            cols: columns to encode. If None, every object, string, and
                categorical column is encoded, as in `category_encoders`. If
                'all', every column is encoded.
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
                [('state', 'county')], keeping their member columns. Each is
                named by joining its columns' names with '|', and a row with
                a missing value in any of them has a missing value in the
                combination.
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
            min_group_size: as in `category_encoders`, the smallest number
                (an int) or share of the rows (a float) that a category needs
                to be encoded on its own. Smaller categories are lumped into
                one group before fitting. None turns lumping off.
            min_group_name: name of the lumped group. If None, the lumped
                categories' names are joined (in sorted order) with '_'.
            combine_min_nan_groups: whether missing values join the lumped
                group: True (if they are themselves too few, the default for
                None), 'force' (always), or False (never).
            composite_cols: as in `category_encoders`, combinations of
                columns to encode as one column each, named by joining their
                names with '|'. Unlike `interactions`, their member columns
                are dropped from the output unless `keep_components` is True.
            keep_components: whether the members of `composite_cols` are also
                encoded on their own and kept in the output.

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
        self.min_group_size = min_group_size
        self.min_group_name = min_group_name
        self.combine_min_nan_groups = combine_min_nan_groups
        self.composite_cols = composite_cols
        self.keep_components = keep_components

    """ Required Methods """

    def _fit(self, X: pd.DataFrame, y: pd.Series | None) -> None:
        """Fits the logit models on all of the training data.

        Args:
            X: validated training data.
            y: validated training outcome.

        Raises:
            ValueError: if a parameter is invalid or `y` is continuous or has
                fewer than two classes.
            TypeError: if a column to encode has unhashable values.

        """
        self._validate_parameters()
        if y is None:
            raise ValueError('LogitEncoder requires y to be passed.')
        self._set_classes(y)
        target = self._class_indices(y)
        self._groups = self._build_groups(X)
        self.interaction_cols_ = [
            group.name for group in self._groups if not group.composite]
        self.composite_members_ = {
            group.name: group.members
            for group in self._groups if group.composite}
        self.cols_ = self._own_columns(X)
        X = self._add_groups(X)
        self.min_group_lumping_ = self._fit_lumping(X)
        X = self._apply_lumping(X)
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
                not seen in fitting, or if `handle_missing` is 'error' and a
                combined column is missing.

        Returns:
            The encoded data, with the columns of `_output_columns`.

        """
        X = self._apply_lumping(self._add_groups(X))
        names = [group.name for group in self._groups]
        if (
                names
                and isinstance(self.handle_missing, str)
                and self.handle_missing == 'error'
                and X[names].isna().to_numpy().any()):
            raise ValueError('Columns to be encoded cannot contain null')
        codes = self._codes(self.ordinal_encoder_.transform(X))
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
                # A series keeps the column's dtype (such as 'category').
                encoded[output.label] = X[output.label]
                continue
            position = positions[self._source_name(output.sources)]
            encoded[output.label] = self._output_values(
                output = output,
                codes = codes[:, position],
                values = values[:, position],
                errors = errors[:, position])
        return pd.DataFrame(encoded, index = X.index)

    def _output_columns(self) -> list[utils.OutputColumn]:
        """Returns the encoder's output columns, in order.

        Each encoded column is replaced, in place, by its value columns (one
        per modeled class), then its standard error columns and count column
        if `return_uncertainty` is True. The members of `composite_cols` are
        left out unless `keep_components` is True. Interaction and composite
        columns follow the input columns.

        Returns:
            The output columns.

        """
        encoded = set(self.cols_)
        dropped = set() if self.keep_components else {
            member
            for group in self._groups if group.composite
            for member in group.members}
        columns: list[utils.OutputColumn] = []
        for column in self._columns:
            if column in dropped:
                continue
            if column in encoded:
                columns.extend(self._encoded_outputs(column, (column,)))
            else:
                columns.append(utils.OutputColumn(
                    label = column,
                    sources = (column,),
                    encoded = False))
        for group in self._groups:
            columns.extend(self._encoded_outputs(group.name, group.members))
        return columns

    """ Public Methods """

    def get_mapping(
        self,
        column: Any = None) -> dict[Any, pd.DataFrame] | pd.DataFrame:
        """Returns tables of each category's encoded values.

        Each table is indexed by a column's categories as they appear in the
        data (a missing value seen in fitting is its own category, NaN, and
        categories lumped by `min_group_size` appear as their group). Its
        columns are the output columns that `transform` makes from that
        column, with the same names: one value column per modeled class and,
        if `return_uncertainty` is True, their standard errors and the
        category's number of training rows. Unless `handle_unknown` or
        `handle_missing` is 'error', a row labeled '<unknown>' gives the
        encoding of a category not seen in fitting, and a row labeled
        '<missing>' the encoding of a missing value if none were seen in
        fitting.

        Args:
            column: an encoded column (or the name of an interaction or
                composite column), or None for every one.

        Raises:
            KeyError: if `column` is not an encoded column.

        Returns:
            The table for `column`, or a dict of every encoded column's
            table.

        """
        check_is_fitted(self, 'mapping_')
        if column is None:
            return {
                name: self._lookup_table(name)
                for name in self._encoded_columns}
        if column not in self._encoded_columns:
            raise KeyError(
                f'{column!r} is not an encoded column. The encoded columns '
                f'are {self._encoded_columns}.')
        return self._lookup_table(column)

    def inverse_transform(self, X: Any) -> pd.DataFrame | np.ndarray:
        """Converts encoded data back to its categories.

        Each row's encoded values for a column are matched to the category
        with the same values (see `get_mapping`). This works for the output
        of `transform` without `y`. It cannot recover training rows encoded
        by `fit_transform` (or `transform` with `y`), which are cross-fitted
        and so have values that no category has, nor categories that were
        unknown in fitting or lumped by `min_group_size` (which come back as
        their group). Values that match no category, or more than one, come
        back missing, with a warning. Columns that `composite_cols` dropped
        are recovered from their composite column.

        Args:
            X: encoded data, with the columns that `transform` returns.

        Raises:
            ValueError: if `X` does not have the columns that `transform`
                returns, or if `drop_invariant` dropped an encoded column's
                values.

        Returns:
            The data with its original columns: categories for the encoded
            columns, and the other columns unchanged.

        """
        check_is_fitted(self, 'mapping_')
        dropped = set(self.invariant_cols_)
        lost = [
            output.label for output in self._output_spec
            if output.label in dropped and output.role == 'value']
        if lost:
            raise ValueError(
                'inverse_transform cannot recover columns whose values '
                f'drop_invariant dropped: {lost}')
        labels = [
            output.label for output in self._output_spec
            if output.label not in dropped]
        frame = self._inverse_input(X, labels)
        decoded: dict[Any, pd.Series] = {}
        for group in self._groups:
            decoded[group.name] = self._decode(group.name, frame)
        result: dict[Hashable, Any] = {}
        for column in self._columns:
            if column in frame.columns and column not in self.cols_:
                values = frame[column]
            elif column in self.cols_:
                values = self._decode(column, frame)
            else:
                values = self._split_member(column, decoded)
            result[column] = self._restore_dtype(column, values)
        output = pd.DataFrame(result, index = frame.index)
        if self.return_df:
            return output
        return output.to_numpy()

    """ Private Methods """

    def _add_groups(self, X: pd.DataFrame) -> pd.DataFrame:
        """Adds the interaction and composite columns to `X`.

        Each is its members' values as text joined by '|' (missing if any
        member is missing), made with `category_encoders`' own joining.

        Args:
            X: validated data.

        Raises:
            ValueError: if '|' in the data makes different combinations of
                values join to the same text.

        Returns:
            `X` with a column for each interaction and composite column.

        """
        if not self._groups:
            return X
        X = X.copy()
        for group in self._groups:
            X[group.name] = ce_utils.BaseEncoder._join_composite(
                X, group.members, group.name).astype(object)
        return X

    def _apply_lumping(self, X: pd.DataFrame) -> pd.DataFrame:
        """Replaces categories lumped by `min_group_size` with their group.

        Args:
            X: data with the encoded columns.

        Returns:
            `X` (copied if anything changed) with lumped categories replaced.

        """
        if not self.min_group_lumping_:
            return X
        X = X.copy()
        for column, lumping in self.min_group_lumping_.items():
            # As in `category_encoders`, None and NaN are one missing group.
            values = X[column].astype(object).where(X[column].notna(), np.nan)
            X[column] = values.map(lumping).fillna(values).astype(object)
        return X

    def _build_groups(self, X: pd.DataFrame) -> list[_Group]:
        """Checks `interactions` and `composite_cols` and returns the groups.

        Args:
            X: validated training data.

        Raises:
            TypeError: if `interactions` or `composite_cols` is not a list or
                tuple.
            ValueError: if a group is not a sequence of at least two columns
                of `X`, or its name is already a column of `X`.

        Returns:
            The interactions, then the composite columns.

        """
        groups: list[_Group] = []
        taken = set(X.columns)
        for parameter, composite in (
                ('interactions', False),
                ('composite_cols', True)):
            value = getattr(self, parameter)
            if not value:
                continue
            if not isinstance(value, (list, tuple)):
                raise TypeError(
                    f'{parameter} must be a list of tuples of column names, '
                    f"such as [('state', 'county')], not {value!r}")
            for members in value:
                if (
                        isinstance(members, str)
                        or not isinstance(members, (list, tuple))
                        or len(members) < _MIN_MEMBERS):
                    raise ValueError(
                        f'Each group in {parameter} must be a sequence of at '
                        f'least two columns, not {members!r}')
                missing = [member for member in members if member not in X]
                if missing:
                    raise ValueError(
                        f'X does not contain the {parameter} columns '
                        f'{missing}')
                name = '|'.join(str(member) for member in members)
                if name in taken:
                    raise ValueError(
                        f'The {parameter} name {name!r} is already a column')
                taken.add(name)
                groups.append(_Group(
                    name = name,
                    members = tuple(members),
                    composite = composite))
        return groups

    def _category_rows(
        self,
        column: Any) -> tuple[list[Any], np.ndarray, np.ndarray]:
        """Returns a column's categories, their codes, and which are real.

        Args:
            column: an encoded column (or combined column) name.

        Returns:
            The category labels (with '<missing>' and '<unknown>' rows for
            missing values not seen in fitting and unknown categories, when
            they have an encoding), their ordinal codes, and whether each is
            a category seen in fitting.

        """
        ordinal = self._ordinal_mapping(column)
        seen = ordinal[ordinal > 0]
        labels: list[Any] = list(seen.index)
        codes = list(seen.to_numpy())
        real = [True] * len(labels)
        index = self._values[column].index
        if (
                ce_utils.MISSING_SENTINEL in index
                and not seen.index.isna().any()):
            labels.append(_MISSING_LABEL)
            codes.append(ce_utils.MISSING_SENTINEL)
            real.append(False)
        if ce_utils.UNKNOWN_SENTINEL in index:
            labels.append(_UNKNOWN_LABEL)
            codes.append(ce_utils.UNKNOWN_SENTINEL)
            real.append(False)
        return (
            labels,
            np.asarray(codes, dtype = np.int64),
            np.asarray(real, dtype = bool))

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

    def _decode(self, column: Any, frame: pd.DataFrame) -> pd.Series:
        """Matches one column's encoded values to its categories.

        Args:
            column: an encoded column (or combined column) name.
            frame: encoded data with the column's value columns.

        Returns:
            Each row's category, or NaN where the values are missing, match
            no category, or match more than one (with a warning for the last
            two).

        """
        labels, codes, real = self._category_rows(column)
        categories = np.asarray(labels, dtype = object)[real]
        targets, _ = self._look_up_column(column, codes[real])
        value_labels = [
            output.label for output in self._output_spec
            if output.encoded and output.role == 'value'
            and self._source_name(output.sources) == column]
        observed = frame[value_labels].to_numpy(dtype = np.float64)
        n_rows = observed.shape[0]
        matches = np.zeros(n_rows, dtype = np.int64)
        first = np.zeros(n_rows, dtype = np.int64)
        block = max(1, _MAX_BLOCK_CELLS // max(1, targets.size))
        for start in range(0, n_rows, block):
            rows = observed[start:start + block]
            close = np.isclose(
                rows[:, None, :],
                targets[None, :, :],
                rtol = _MATCH_RTOL,
                atol = _MATCH_ATOL).all(axis = 2)
            matches[start:start + block] = close.sum(axis = 1)
            first[start:start + block] = close.argmax(axis = 1)
        decoded = np.full(n_rows, np.nan, dtype = object)
        single = matches == 1
        decoded[single] = categories[first[single]]
        missing = np.isnan(observed).any(axis = 1)
        ambiguous = int((matches > 1).sum())
        unmatched = int(((matches == 0) & ~missing).sum())
        if ambiguous:
            warnings.warn(
                f'{ambiguous} rows of {column!r} match more than one '
                'category (whose encoded values are the same) and were set '
                'to missing.',
                UserWarning,
                stacklevel = 3)
        if unmatched:
            warnings.warn(
                f'{unmatched} rows of {column!r} match no category and were '
                'set to missing. They may be unknown categories or '
                'cross-fitted training rows.',
                UserWarning,
                stacklevel = 3)
        return pd.Series(decoded, index = frame.index)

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
        roles = [
            ('value', index, suffix)
            for index, suffix in enumerate(class_suffixes)]
        if self.return_uncertainty:
            roles += [
                ('se', index, f'{suffix}_se')
                for index, suffix in enumerate(class_suffixes)]
            roles.append(('count', 0, '_count'))
        return [
            utils.OutputColumn(
                label = label if suffix == '' else f'{label}{suffix}',
                sources = sources,
                suffix = suffix,
                role = role,
                class_index = index)
            for role, index, suffix in roles]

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
        if self.model != 'univariate' or codes.shape[1] <= 1:
            return settings.fit(codes = codes, target = target)
        results = Parallel(n_jobs = self.n_jobs)(
            delayed(settings.fit)(codes = codes[:, [column]], target = target)
            for column in range(codes.shape[1]))
        return _logit_models.LogitEncodings(
            columns = [result.columns[0] for result in results],
            n_iter = max(result.n_iter for result in results))

    def _fit_lumping(self, X: pd.DataFrame) -> dict[Any, dict[Any, Any]]:
        """Finds the categories that `min_group_size` lumps together.

        Uses `category_encoders`' own rule (`build_min_group_map`), so the
        groups are the same as its encoders'.

        Args:
            X: training data with the encoded columns.

        Returns:
            For each encoded column with lumped categories, the group that
            each lumped category joins.

        """
        if self.min_group_size is None:
            return {}
        threshold = float(self.min_group_size)
        if isinstance(self.min_group_size, float):
            threshold = self.min_group_size * len(X)
        combine = (
            True if self.combine_min_nan_groups is None
            else self.combine_min_nan_groups)
        lumping: dict[Any, dict[Any, Any]] = {}
        for column in self._encoded_columns:
            sizes = X[column].astype(object).where(
                X[column].notna(), np.nan).value_counts(dropna = False)
            _, groups = ce_utils.build_min_group_map(
                sizes, threshold, self.min_group_name, combine)
            if groups:
                lumping[column] = groups
        return lumping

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

    def _inverse_input(self, X: Any, labels: list[Any]) -> pd.DataFrame:
        """Checks the input of `inverse_transform` and makes it a DataFrame.

        Args:
            X: encoded data, as a DataFrame or two-dimensional array.
            labels: the columns that `transform` returns.

        Raises:
            ValueError: if `X` does not have those columns.

        Returns:
            `X` as a DataFrame with those columns.

        """
        if isinstance(X, pd.DataFrame):
            missing = [label for label in labels if label not in X.columns]
            if missing:
                raise ValueError(
                    f'X is missing the transformed columns {missing}')
            return X
        array = np.asarray(X, dtype = object)
        if array.ndim != 2 or array.shape[1] != len(labels):  # noqa: PLR2004
            raise ValueError(
                f'X must have the {len(labels)} columns that transform '
                f'returns, not shape {array.shape}')
        return pd.DataFrame(array, columns = labels)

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
            values[:, position], errors[:, position] = self._look_up_column(
                column, codes[:, position])
        return values, errors

    def _look_up_column(
        self,
        column: Any,
        codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Encodes one column's ordinal codes with the model fit on all data.

        Args:
            column: the encoded column (or combined column) name.
            codes: the column's ordinal codes.

        Returns:
            The values and standard errors (NaN unless `return_uncertainty`
            is True), with one row per code and one column per modeled
            class. Codes without a mapping are NaN.

        """
        shape = (codes.size, self.modeled_classes_.size)
        values = np.full(shape, np.nan)
        errors = np.full(shape, np.nan)
        frame = self._values[column]
        locations = frame.index.get_indexer(pd.Index(codes))
        found = locations >= 0
        values[found] = frame.to_numpy()[locations[found]]
        error_frame = self._errors.get(column)
        if error_frame is not None:
            errors[found] = error_frame.to_numpy()[locations[found]]
        return values, errors

    def _lookup_table(self, column: Any) -> pd.DataFrame:
        """Makes one column's table for `get_mapping`.

        Args:
            column: an encoded column (or combined column) name.

        Returns:
            The column's categories with their encoded values (and, if
            `return_uncertainty` is True, standard errors and counts).

        """
        labels, codes, _ = self._category_rows(column)
        values, errors = self._look_up_column(column, codes)
        data = {
            output.label: self._output_values(
                output = output,
                codes = codes,
                values = values,
                errors = errors)
            for output in self._output_spec
            if output.encoded and self._source_name(output.sources) == column}
        index = pd.Index(labels, dtype = object, name = 'category')
        return pd.DataFrame(data, index = index)

    def _ordinal_mapping(self, column: Any) -> pd.Series:
        """Returns a column's mapping from categories to ordinal codes.

        Args:
            column: an encoded column (or combined column) name.

        Returns:
            The fitted `ordinal_encoder_`'s mapping for `column`.

        """
        for switch in cast(
                'list[dict[str, Any]]',
                self.ordinal_encoder_.category_mapping):
            if switch['col'] == column:
                return cast('pd.Series', switch['mapping'])
        raise KeyError(column)

    def _output_values(
        self,
        output: utils.OutputColumn,
        codes: np.ndarray,
        values: np.ndarray,
        errors: np.ndarray) -> np.ndarray:
        """Returns one output column's values.

        Args:
            output: the output column.
            codes: ordinal codes of the column it comes from.
            values: encoded values, with one column per modeled class.
            errors: standard errors, with one column per modeled class.

        Returns:
            The counts, standard errors, or values that `output` holds.

        """
        if output.role == 'count':
            name = self._source_name(output.sources)
            counts: np.ndarray = self._counts[name].reindex(codes).fillna(
                0.0).to_numpy(dtype = np.float64)
            return counts
        if output.role == 'se':
            return errors[:, output.class_index]
        return values[:, output.class_index]

    def _own_columns(self, X: pd.DataFrame) -> list[Any]:
        """Returns the input columns that are encoded on their own.

        These are the columns that `cols` selects, without the members of
        `composite_cols` unless `keep_components` is True, in which case all
        of the members are encoded on their own, as in `category_encoders`.

        Args:
            X: validated training data.

        Returns:
            The columns, in the order of `X`.

        """
        selected = set(self.cols_)
        members = {
            member
            for group in self._groups if group.composite
            for member in group.members}
        if self.keep_components:
            selected |= members
        else:
            selected -= members
        return [column for column in X.columns if column in selected]

    def _restore_dtype(self, column: Any, values: pd.Series) -> pd.Series:
        """Converts recovered values back to their column's original dtype.

        Args:
            column: an input column.
            values: its recovered values.

        Returns:
            `values` with the column's dtype from fitting, or unchanged if
            they cannot be converted (such as integers with missing values).

        """
        dtype = self._dtypes.get(column)
        if dtype is None:
            return values
        try:
            return values.astype(dtype)
        except (TypeError, ValueError):
            return values

    def _set_classes(self, y: pd.Series) -> None:
        """Stores the outcome's classes and chooses the reference class.

        Args:
            y: training outcome.

        Raises:
            ValueError: if `y` is continuous or has fewer than two classes.

        """
        if type_of_target(y.to_numpy()) == 'continuous':
            raise ValueError(
                'LogitEncoder needs a categorical outcome (binary or '
                'multiclass), but y is continuous. Use a target encoder for '
                'a continuous outcome.')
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
            n_classes = self.classes_.size,
            uncertainty = bool(self.return_uncertainty))

    def _source_name(self, sources: tuple[Any, ...]) -> Any:
        """Returns the encoded column that an output column comes from.

        Args:
            sources: the output column's input columns.

        Returns:
            The input column, or the combined column's name for several.

        """
        if len(sources) == 1:
            return sources[0]
        return '|'.join(str(source) for source in sources)

    def _split_member(
        self,
        column: Any,
        decoded: dict[Any, pd.Series]) -> pd.Series:
        """Recovers a composite member that is not in the output.

        Args:
            column: a member of a composite column.
            decoded: each combined column's recovered categories.

        Raises:
            ValueError: if `column` is not a member of a composite column.

        Returns:
            The member's values, split from its composite column's
            categories (as text).

        """
        for group in self._groups:
            if group.composite and column in group.members:
                position = group.members.index(column)
                combined = decoded[group.name]
                return combined.map(
                    lambda value, at = position: value.split('|')[at]
                    if isinstance(value, str) else np.nan)
        raise ValueError(f'Cannot recover the column {column!r}')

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
        """Checks the encoder's logit-specific and lumping parameters.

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
        if self.C is not None and not (
                _is_number(self.C) and self.C > 0):
            raise ValueError(f'C must be positive or None, not {self.C!r}')
        if not (_is_number(self.l1_ratio) and 0 <= self.l1_ratio <= 1):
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
        self._validate_lumping_parameters()

    def _validate_lumping_parameters(self) -> None:
        """Checks the `min_group_size` parameters, as `category_encoders` does.

        Raises:
            ValueError: if a lumping parameter has an invalid value or they
                conflict.

        """
        if self.min_group_size is not None and not (
                _is_number(self.min_group_size) and self.min_group_size > 0):
            raise ValueError(
                'min_group_size must be a positive number or None, not '
                f'{self.min_group_size!r}')
        if self.min_group_name is not None and self.min_group_size is None:
            raise ValueError(
                '`min_group_name` only works when `min_group_size` is set.')
        if self.combine_min_nan_groups not in _COMBINE_OPTIONS:
            raise ValueError(
                "'combine_min_nan_groups' should be one of: ['force', True, "
                'False, None].')
        if (
                self.combine_min_nan_groups == 'force'
                and self.handle_missing == 'return_nan'):
            raise ValueError(
                "Cannot have `handle_missing` == 'return_nan' and "
                "'combine_min_nan_groups' == 'force'.")

    """ Properties """

    @property
    def mapping(self) -> dict[Any, pd.Series | pd.DataFrame]:
        """Returns `mapping_`, under `category_encoders`' name.

        Returns:
            The fitted mapping from ordinal codes to encoded values.

        """
        return self.mapping_

    @property
    def ordinal_encoder(self) -> OrdinalEncoder:
        """Returns `ordinal_encoder_`, under `category_encoders`' name.

        Returns:
            The fitted ordinal encoder.

        """
        return self.ordinal_encoder_

    @property
    def _encoded_columns(self) -> list[Any]:
        """Returns every column that is encoded, including combined columns.

        Returns:
            `cols_` followed by the interaction and composite columns.

        """
        return [*self.cols_, *(group.name for group in self._groups)]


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
        n_classes: number of classes of the outcome.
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
    n_classes: int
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
            n_classes = self.n_classes,
            encoding = self.encoding,
            model = self.model,
            backend = self.backend,
            C = self.C,
            l1_ratio = self.l1_ratio,
            reference = self.reference,
            max_iter = self.max_iter,
            uncertainty = self.uncertainty)


def _is_number(value: Any) -> bool:
    """Returns whether `value` is a real number (and not a boolean).

    Args:
        value: value to check.

    Returns:
        Whether `value` is an int or float (of Python or numpy) other than a
        boolean.

    """
    return isinstance(value, numbers.Real) and not isinstance(
        value, (bool, np.bool_))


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
    shape = (test.size, codes.shape[1], settings.n_classes - 1)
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
