"""Tests that `LogitEncoder` is a drop-in for `category_encoders`' encoders.

Also tests edge cases and the input checks of `logit_encode.utils`.
"""

from __future__ import annotations

import inspect
import pickle
import warnings
from collections.abc import Callable
from typing import Any

import category_encoders as ce
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from logit_encode import LogitEncoder, _logit_models


def make_data(n_rows: int = 400, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Makes data with every kind of column that encoders meet.

    Args:
        n_rows: number of rows.
        seed: random seed.

    Returns:
        The features (object, categorical, boolean, numeric, rare-category,
        and constant columns) and a binary outcome.

    """
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        'color': rng.choice(['red', 'blue', 'green', 'gold'], n_rows),
        'size': pd.Categorical(rng.choice(['S', 'M', 'L'], n_rows)),
        'flag': rng.choice([True, False], n_rows),
        'price': rng.normal(size = n_rows),
        'rare': rng.choice(['a'] * 50 + ['b', 'c', 'd'], n_rows),
        'constant': 'same'})
    X.loc[::17, 'color'] = np.nan
    return X, pd.Series(rng.binomial(1, 0.4, n_rows))


def outcome(make: Callable[[], Any], fit: tuple, data: Any) -> tuple:
    """Fits an encoder and summarizes its output, or the error it raised.

    Args:
        make: makes the encoder.
        fit: arguments to `fit`.
        data: data to transform.

    Returns:
        The output's type, columns (or shape), and feature names, or the
        error's type.

    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            encoder = make().fit(*fit)
            output = encoder.transform(data)
        except (ValueError, TypeError, KeyError) as error:
            return ('error', type(error).__name__)
    columns = list(output.columns) if hasattr(output, 'columns') else None
    return (
        type(output).__name__,
        columns,
        np.shape(output),
        [str(name) for name in encoder.get_feature_names_out()])


X, Y = make_data()
NEW = X.head(5).copy()
NEW.loc[0, 'color'] = 'purple'
SCENARIOS: dict[str, tuple[dict[str, Any], tuple, Any]] = {
    'default columns': ({}, (X, Y), X),
    'explicit columns': ({'cols': ['color', 'rare']}, (X, Y), X),
    'array output': ({'cols': ['color'], 'return_df': False}, (X, Y), X),
    'series input': ({}, (X['color'], Y), X['color']),
    'list input': (
        {'cols': [0]}, (X[['color', 'price']].to_numpy().tolist(), Y),
        X[['color', 'price']].to_numpy().tolist()),
    'flat list input': ({'cols': [0]}, (X['color'].tolist(), Y),
                        X['color'].tolist()),
    'array input': ({'cols': [0]}, (X[['color', 'price']].to_numpy(), Y),
                    X[['color', 'price']].to_numpy()),
    'extra columns': ({'cols': ['color']}, (X[['color', 'price']], Y),
                      X[['color', 'flag', 'price']]),
    'array after frame': ({'cols': ['color']}, (X[['color', 'price']], Y),
                          X[['color', 'price']].to_numpy()),
    'missing column': ({'cols': ['color']}, (X[['color', 'price']], Y),
                       X[['price']]),
    'missing cols column': ({'cols': ['nothing']}, (X, Y), X),
    'drop invariant': ({'drop_invariant': True}, (X, Y), X),
    'composite': ({'composite_cols': [('color', 'rare')]}, (X, Y), X),
    'composite kept': ({'composite_cols': [('color', 'rare')],
                        'keep_components': True}, (X, Y), X),
    'min group size': ({'cols': ['rare'], 'min_group_size': 20}, (X, Y), X),
    'min group share': ({'cols': ['rare'], 'min_group_size': 0.05,
                         'min_group_name': 'other'}, (X, Y), X)}
for handle in ('value', 'return_nan', 'error', -1.5):
    SCENARIOS[f'handle_unknown={handle}'] = (
        {'cols': ['color'], 'handle_unknown': handle}, (X, Y), NEW)
    SCENARIOS[f'handle_missing={handle}'] = (
        {'cols': ['color'], 'handle_missing': handle}, (X, Y), NEW)


""" Drop-in Compatibility """


@pytest.mark.parametrize('name', list(SCENARIOS))
def test_same_output_as_category_encoders(name: str) -> None:
    """Outputs have the same type, columns, and names as TargetEncoder's."""
    kwargs, fit, data = SCENARIOS[name]
    expected = outcome(lambda: ce.TargetEncoder(**kwargs), fit, data)
    actual = outcome(lambda: LogitEncoder(**kwargs), fit, data)
    assert actual == expected


def test_shared_parameters_in_the_same_order() -> None:
    """Parameters shared with TargetEncoder come in the same order."""
    target = list(inspect.signature(ce.TargetEncoder).parameters)
    logit = list(inspect.signature(LogitEncoder).parameters)
    shared = [name for name in target if name in logit]
    assert [name for name in logit if name in shared] == shared
    specific = {'min_samples_leaf', 'smoothing', 'hierarchy'}
    assert set(target) - set(logit) == specific


def test_positional_parameters() -> None:
    """The shared parameters can be passed by position."""
    encoder = LogitEncoder(1, ['color'], True, False, 'return_nan', 'error')
    assert encoder.get_params()['cols'] == ['color']
    assert encoder.handle_missing == 'return_nan'
    assert encoder.handle_unknown == 'error'


def test_category_encoders_attributes() -> None:
    """Attributes and methods that category_encoders code uses exist."""
    encoder = LogitEncoder(cols = ['color'], drop_invariant = True).fit(X, Y)
    assert encoder.mapping is encoder.mapping_
    assert encoder.ordinal_encoder is encoder.ordinal_encoder_
    assert encoder.invariant_cols is encoder.invariant_cols_
    assert list(encoder.feature_names_out_) == list(
        encoder.get_feature_names_out())
    assert list(encoder.get_feature_names_in()) == list(X.columns)
    with pytest.warns(FutureWarning, match = 'deprecated'):
        names = encoder.get_feature_names()
    assert list(names) == list(encoder.get_feature_names_out())
    data = LogitEncoder(cols = ['color'], return_df = False).fit(X, Y)
    assert isinstance(data.transform(X, override_return_df = True),
                      pd.DataFrame)


def test_lumping_matches_category_encoders() -> None:
    """`min_group_size` lumps the same categories as category_encoders."""
    for size, name, combine in ((20, None, None), (0.05, 'other', 'force'),
                                (20, 'x', False)):
        options = {
            'cols': ['rare'], 'min_group_size': size,
            'min_group_name': name, 'combine_min_nan_groups': combine}
        ours = LogitEncoder(**options).fit(X, Y)
        theirs = ce.TargetEncoder(**options).fit(X, Y)
        assert ours.min_group_lumping_ == theirs.min_group_lumping_


def test_extra_columns_keep_their_place() -> None:
    """Extra transform columns pass through where they were in the input."""
    encoder = LogitEncoder(cols = ['color']).fit(X[['color', 'price']], Y)
    output = encoder.transform(X[['color', 'flag', 'price']])
    assert list(output.columns) == ['color', 'flag', 'price']
    assert output['flag'].equals(X['flag'])
    with pytest.raises(ValueError, match = 'same order|feature names'):
        encoder.transform(X[['price', 'color', 'flag']])


def test_default_columns_skip_booleans() -> None:
    """As in category_encoders, booleans are not encoded by default."""
    encoder = LogitEncoder().fit(X, Y)
    assert encoder.cols_ == ['color', 'size', 'rare', 'constant']


def test_passthrough_columns_keep_their_dtype() -> None:
    """Columns that are not encoded keep their dtype, such as 'category'."""
    output = LogitEncoder(cols = ['color']).fit(X, Y).transform(X)
    assert isinstance(output['size'].dtype, pd.CategoricalDtype)
    assert output['flag'].dtype == bool


def test_pickle_round_trip() -> None:
    """A fitted encoder survives pickling."""
    encoder = LogitEncoder(cols = ['color'], return_uncertainty = True)
    encoder.fit(X, Y)
    copy = pickle.loads(pickle.dumps(encoder))  # noqa: S301
    pd.testing.assert_frame_equal(copy.transform(X), encoder.transform(X))


def test_composite_ambiguity_raises() -> None:
    """A '|' in the data that makes combinations collide raises an error."""
    data = pd.DataFrame({'a': ['x|y', 'x', 'p'] * 20, 'b': ['z', 'y|z', 'q'] * 20})
    with pytest.raises(ValueError, match = 'ambiguous'):
        LogitEncoder(composite_cols = [('a', 'b')]).fit(data, [0, 1, 1] * 20)


""" Edge Cases """


def test_classes_whose_names_end_like_suffixes() -> None:
    """Class names that end in 'se' are not taken for standard errors."""
    rng = np.random.default_rng(3)
    data = pd.DataFrame({'color': rng.choice(['a', 'b', 'c'], 300)})
    outcome_values = pd.Series(rng.choice(['case', 'false', 'house'], 300))
    encoder = LogitEncoder(return_uncertainty = True, cv = None)
    output = encoder.fit(data, outcome_values).transform(data)
    modeled = list(encoder.modeled_classes_)
    expected = [
        *(f'color_{name}' for name in modeled),
        *(f'color_{name}_se' for name in modeled),
        'color_count']
    assert list(output.columns) == expected
    assert (output.filter(like = '_se') > 0).all().all()


def test_duplicate_output_columns_raise() -> None:
    """An output name that would appear twice raises an error."""
    data = pd.DataFrame({'a': ['x', 'y'] * 30, 'a_maybe': [1.0, 2.0] * 30})
    labels = ['no', 'maybe', 'yes', 'no'] * 15
    with pytest.raises(ValueError, match = 'duplicate columns'):
        LogitEncoder(cols = ['a']).fit(data, labels)
    # A class named 'count' collides with the count column.
    counted = ['count', 'other', 'third', 'other'] * 15
    with pytest.raises(ValueError, match = 'duplicate columns'):
        LogitEncoder(cols = ['a'], return_uncertainty = True).fit(
            data, counted)


@pytest.mark.parametrize(('data', 'error', 'message'), [
    (sparse.csr_matrix(np.ones((4, 2))), TypeError, 'sparse'),
    (np.ones(4), ValueError, 'Expected 2D'),
    (np.ones((2, 2, 2)), ValueError, 'Expected 2D'),
    (np.ones((0, 2)), ValueError, '0 sample'),
    (np.ones((4, 0)), ValueError, '0 feature'),
    (np.ones((4, 2)) + 1j, ValueError, 'Complex'),
    (pd.DataFrame([[1, 2]] * 4, columns = ['a', 'a']), ValueError,
     'duplicate columns')])
def test_invalid_inputs(data: Any, error: type, message: str) -> None:
    """Invalid inputs raise clear errors."""
    with pytest.raises(error, match = message):
        LogitEncoder(cols = 'all').fit(data, [0, 1, 0, 1][:np.shape(data)[0]])


@pytest.mark.parametrize(('target', 'message'), [
    (pd.DataFrame({'a': [0, 1] * 10, 'b': [1, 0] * 10}), 'one-dimensional'),
    (np.ones((20, 2)), 'one-dimensional'),
    ([0, 1] * 5, 'inconsistent numbers'),
    (np.linspace(0, 1, 20), 'continuous'),
    ([0.0, np.nan] * 10, 'missing values')])
def test_invalid_outcomes(target: Any, message: str) -> None:
    """Invalid outcomes raise clear errors."""
    data = pd.DataFrame({'a': ['x', 'y'] * 10})
    with pytest.raises(ValueError, match = message):
        LogitEncoder().fit(data, target)


def test_one_column_outcomes() -> None:
    """A one-column DataFrame or array is accepted as the outcome."""
    data = pd.DataFrame({'a': ['x', 'y', 'z', 'x'] * 10})
    target = np.array([0, 1, 1, 0] * 10)
    expected = LogitEncoder(cv = None).fit(data, target).transform(data)
    for shaped in (target.reshape(-1, 1), pd.DataFrame({'y': target})):
        actual = LogitEncoder(cv = None).fit(data, shaped).transform(data)
        pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize(('params', 'message'), [
    ({'C': '1'}, 'C must be'),
    ({'C': True}, 'C must be'),
    ({'l1_ratio': True}, 'l1_ratio must be'),
    ({'l1_ratio': None}, 'l1_ratio must be'),
    ({'cv': True}, 'cv must be'),
    ({'max_iter': 2.5}, 'max_iter must be'),
    ({'min_group_size': -1}, 'min_group_size must be'),
    ({'min_group_name': 'x'}, 'only works'),
    ({'min_group_size': 5, 'combine_min_nan_groups': 'maybe'},
     'combine_min_nan_groups'),
    ({'min_group_size': 5, 'combine_min_nan_groups': 'force',
      'handle_missing': 'return_nan'}, 'Cannot have'),
    ({'handle_missing': ['value']}, 'handle_missing must be')])
def test_invalid_parameter_values(params: dict, message: str) -> None:
    """Invalid parameter values raise ValueErrors when fitting."""
    with pytest.raises(ValueError, match = message):
        LogitEncoder(**params).fit(X, Y)


@pytest.mark.parametrize('parameter', ['interactions', 'composite_cols'])
def test_combinations_must_be_lists(parameter: str) -> None:
    """`interactions` and `composite_cols` must be lists of tuples."""
    with pytest.raises(TypeError, match = 'list of tuples'):
        LogitEncoder(**{parameter: 'color'}).fit(X, Y)


def test_unhashable_categories_raise() -> None:
    """A category that cannot be hashed raises a TypeError."""
    data = pd.DataFrame({'a': [{'x': 1}, 'y'] * 10})
    with pytest.raises(TypeError, match = 'hashable'):
        LogitEncoder().fit(data, [0, 1] * 10)


def test_constant_and_all_missing_columns() -> None:
    """Columns with one category, or only missing values, still encode."""
    data = pd.DataFrame({
        'constant': ['same'] * 40,
        'missing': [np.nan] * 40,
        'color': ['a', 'b'] * 20}).astype(object)
    target = [0, 1, 1, 0] * 10
    for C in (1.0, None):
        output = LogitEncoder(cols = 'all', C = C, cv = None).fit(
            data, target).transform(data)
        assert np.isfinite(output.to_numpy(dtype = float)).all()


def test_callable_and_numeric_missing_and_unknown_values() -> None:
    """Callables and numbers set the values of unknown categories."""
    encoder = LogitEncoder(
        cols = ['color'],
        cv = None,
        handle_unknown = lambda value, mapping: 9.0).fit(X, Y)
    assert encoder.transform(NEW)['color'].iloc[0] == 9.0
    with pytest.raises(ValueError, match = 'collides'):
        LogitEncoder(
            cols = ['color'],
            encoding = 'coefficient',
            cv = None,
            handle_unknown = 0.0).fit(X, Y)


def test_transform_outcome_with_new_class_raises() -> None:
    """An outcome passed to `transform` must use the fitted classes."""
    encoder = LogitEncoder(cols = ['color']).fit(X, Y)
    with pytest.raises(ValueError, match = 'fitted classes'):
        encoder.transform(X, Y.replace({1: 2}))


def test_cross_fitting_falls_back_with_too_few_rows() -> None:
    """With too few rows of a class for two folds, values are not crossed."""
    encoder = LogitEncoder(cols = ['color'], random_state = 0).fit(X, Y)
    small = X.head(3)
    pd.testing.assert_frame_equal(
        encoder.transform(small, pd.Series([0, 0, 1], index = small.index)),
        encoder.transform(small))


def test_statsmodels_unpenalized_reports_iterations() -> None:
    """The unpenalized statsmodels fit reports its iterations."""
    encoder = LogitEncoder(
        cols = ['color'], backend = 'statsmodels', C = None, cv = None)
    assert encoder.fit(X, Y).n_iter_ >= 1


def test_feature_names_with_input_features() -> None:
    """`input_features` renames the output, including expanded columns."""
    data = pd.DataFrame({'a': ['x', 'y', 'z'] * 20, 'b': [1.0, 2.0, 3.0] * 20})
    target = ['no', 'maybe', 'yes'] * 20
    encoder = LogitEncoder(cols = [0], return_uncertainty = True).fit(
        data.to_numpy(), target)
    names = encoder.get_feature_names_out(['first', 'second'])
    modeled = list(encoder.modeled_classes_)
    assert list(names) == [
        *(f'first_{name}' for name in modeled),
        *(f'first_{name}_se' for name in modeled),
        'first_count', 'second']


""" Model Module """


def test_model_module_rejects_bad_options() -> None:
    """The model functions reject unknown options."""
    data = _logit_models.aggregate(
        np.array([[1], [2], [1], [2]]), np.array([0, 1, 1, 0]))
    with pytest.raises(ValueError, match = 'reference must be'):
        _logit_models.build_design(data, 'last')  # type: ignore[arg-type]
    design = _logit_models.build_design(data, 'first')
    with pytest.raises(ValueError, match = 'backend must be'):
        _logit_models.fit_logit(
            matrix = design.matrix, target = data.target,
            weights = data.weights, backend = 'r',  # type: ignore[arg-type]
            C = 1.0, l1_ratio = 0.0, max_iter = 10)
    with pytest.raises(ValueError, match = 'encoding must be'):
        _logit_models.compute_encodings(
            design = design, data = data, fits = [],
            encoding = 'odds', ridge = 1.0,  # type: ignore[arg-type]
            uncertainty = False)
    with pytest.raises(ValueError, match = 'model must be'):
        _logit_models.fit_encodings(
            codes = np.array([[1], [2]]), target = np.array([0, 1]),
            reference_class = 0, n_classes = 2, encoding = 'log_odds',
            model = 'mixed', backend = 'sklearn',  # type: ignore[arg-type]
            C = 1.0, l1_ratio = 0.0, reference = 'first', max_iter = 10,
            uncertainty = False)


def test_model_module_without_columns() -> None:
    """With no columns, the model is intercept-only."""
    encodings = _logit_models.fit_encodings(
        codes = np.zeros((4, 0), dtype = np.int64),
        target = np.array([0, 1, 1, 0]),
        reference_class = 0, n_classes = 2, encoding = 'log_odds',
        model = 'joint', backend = 'sklearn', C = 1.0, l1_ratio = 0.0,
        reference = 'first', max_iter = 10, uncertainty = True)
    assert encodings.columns == []
    assert encodings.n_iter == 1


def test_missing_interaction_with_error_handling() -> None:
    """A missing interaction raises with `handle_missing = 'error'`."""
    data = pd.DataFrame({'a': ['x', 'y'] * 20, 'b': ['p', 'q', 'r', 's'] * 10})
    encoder = LogitEncoder(
        cols = ['a'],
        interactions = [('a', 'b')],
        handle_missing = 'error').fit(data, [0, 1, 1, 0] * 10)
    with pytest.raises(ValueError, match = 'cannot contain null'):
        encoder.transform(data.assign(b = np.nan))


def test_single_column_name_for_cols() -> None:
    """`cols` may name one column without a list, as in category_encoders."""
    encoder = LogitEncoder(cols = 'color').fit(X, Y)
    assert encoder.cols_ == ['color']
