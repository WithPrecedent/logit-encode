"""Tests of `LogitEncoder`."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.special import expit, logit
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.utils.estimator_checks import parametrize_with_checks

from logit_encode import LogitEncoder

CROSS_FIT_XFAILS = {
    'check_transformer_general': (
        'cross-fitting makes fit_transform differ from fit().transform() '
        'by design, as with sklearn.preprocessing.TargetEncoder'),
    'check_transformer_data_not_an_array': (
        'runs the same fit_transform and transform comparison')}


def make_data(
    n_rows: int = 2000,
    seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Makes data with two informative categorical columns and noise.

    Args:
        n_rows: number of rows.
        seed: random seed.

    Returns:
        The features and a binary outcome.

    """
    rng = np.random.default_rng(seed)
    color = rng.choice(['red', 'green', 'blue', 'gold'], size = n_rows)
    size = rng.choice(['small', 'large', 'medium'], size = n_rows)
    noise = rng.normal(size = n_rows)
    effects = {'red': 1.0, 'green': -0.5, 'blue': 0.0, 'gold': 0.6}
    sizes = {'small': -0.8, 'large': 0.4, 'medium': 0.0}
    predictor = (
        pd.Series(color).map(effects).to_numpy()
        + pd.Series(size).map(sizes).to_numpy()
        + 0.3 * noise)
    y = rng.binomial(1, expit(predictor - 0.2))
    X = pd.DataFrame({'color': color, 'size': size, 'noise': noise})
    return X, pd.Series(y, name = 'y')


def encode_levels(
    encoder: LogitEncoder,
    X: pd.DataFrame,
    column: str) -> pd.Series:
    """Returns each category's encoded value from a fitted encoder.

    Args:
        encoder: fitted encoder.
        X: data with the column.
        column: column to look up.

    Returns:
        The encoded value of each category, indexed by category.

    """
    levels = pd.DataFrame({name: X[name].iloc[0] for name in X}, index = [0])
    values = {}
    for level in X[column].unique():
        row = levels.copy()
        row[column] = level
        values[level] = encoder.transform(row)[column].iloc[0]
    return pd.Series(values)


def first_seen_dummies(X: pd.DataFrame) -> pd.DataFrame:
    """Dummy-codes columns with each one's first category as the reference.

    This matches `LogitEncoder(reference = 'first')`, whose reference level
    is the first category seen rather than the first in sorted order.

    Args:
        X: categorical columns.

    Returns:
        The dummies, named '<column>_<category>'.

    """
    ordered = X.apply(
        lambda column: pd.Categorical(column, categories = column.unique()))
    return pd.get_dummies(ordered, drop_first = True, dtype = float)


""" sklearn Compatibility """


@parametrize_with_checks(
    [LogitEncoder(),
     LogitEncoder(cols = 'all', cv = None),
     LogitEncoder(cols = 'all', model = 'joint', backend = 'statsmodels',
                  encoding = 'marginal_effect', cv = None),
     LogitEncoder(cols = 'all', encoding = 'coefficient'),
     LogitEncoder(cols = 'all', model = 'univariate', cv = None,
                  return_uncertainty = True)],
    expected_failed_checks = lambda estimator: (
        {} if estimator.cv is None or estimator.cols is None
        else CROSS_FIT_XFAILS))
def test_sklearn_estimator_checks(estimator, check) -> None:
    """The encoder passes sklearn's estimator checks."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        check(estimator)


def test_pipeline_cross_validation_and_grid_search() -> None:
    """The encoder works in a pipeline, cross-validation, and grid search."""
    X, y = make_data()
    pipeline = make_pipeline(
        LogitEncoder(cols = ['color', 'size'], random_state = 0),
        LogisticRegression())
    scores = cross_val_score(pipeline, X, y, cv = 3, scoring = 'roc_auc')
    assert scores.mean() > 0.6
    search = GridSearchCV(
        pipeline,
        {'logitencoder__encoding': ['log_odds', 'marginal_effect'],
         'logitencoder__model': ['univariate', 'joint']},
        cv = 3,
        scoring = 'roc_auc')
    search.fit(X, y)
    assert search.best_score_ > 0.6


def test_column_transformer_and_set_output() -> None:
    """The encoder works in a column transformer with pandas output."""
    X, y = make_data()
    transformer = ColumnTransformer(
        [('logit', LogitEncoder(), ['color', 'size'])],
        remainder = 'passthrough')
    transformer.set_output(transform = 'pandas')
    encoded = transformer.fit_transform(X, y)
    assert list(encoded.columns) == [
        'logit__color', 'logit__size', 'remainder__noise']
    encoder = LogitEncoder(return_df = False).set_output(transform = 'pandas')
    assert isinstance(encoder.fit_transform(X, y), pd.DataFrame)


def test_clone_and_parameters_are_unchanged_by_fit() -> None:
    """Fitting stores fitted state in attributes ending with '_'."""
    X, y = make_data()
    encoder = LogitEncoder()
    params = encoder.get_params()
    encoder.fit(X, y)
    assert encoder.get_params() == params
    assert encoder.cols_ == ['color', 'size']
    assert not hasattr(clone(encoder), 'mapping_')


def test_get_feature_names_out() -> None:
    """Output names match the input names, without dropped columns."""
    X, y = make_data()
    encoder = LogitEncoder().fit(X, y)
    assert list(encoder.get_feature_names_out()) == ['color', 'size', 'noise']
    X = X.assign(constant = 'same')
    encoder = LogitEncoder(drop_invariant = True).fit(X, y)
    assert encoder.invariant_cols_ == ['constant']
    assert list(encoder.get_feature_names_out()) == ['color', 'size', 'noise']
    assert list(encoder.transform(X).columns) == ['color', 'size', 'noise']


def test_numpy_input_and_output() -> None:
    """Arrays are accepted and returned, with integer column names."""
    X, y = make_data()
    array = X[['color', 'size']].to_numpy()
    encoder = LogitEncoder(cols = [0, 1], return_df = False, cv = None)
    encoded = encoder.fit_transform(array, y.to_numpy())
    assert isinstance(encoded, np.ndarray)
    assert encoded.dtype == np.float64
    frame_encoder = LogitEncoder(cv = None).fit(X[['color', 'size']], y)
    np.testing.assert_allclose(
        encoded,
        frame_encoder.transform(X[['color', 'size']]).to_numpy())


def test_string_outcomes() -> None:
    """A string outcome is modeled with its second sorted value as 1."""
    X, y = make_data()
    labels = y.map({0: 'no', 1: 'yes'})
    numeric = LogitEncoder(cv = None).fit(X, y).transform(X)
    strings = LogitEncoder(cv = None).fit(X, labels)
    pd.testing.assert_frame_equal(numeric, strings.transform(X))
    assert list(strings.classes_) == ['no', 'yes']


""" Encoding Values """


def test_unpenalized_univariate_values_have_closed_forms() -> None:
    """Without a penalty, a univariate model reproduces the level rates."""
    X, y = make_data(n_rows = 5000)
    rates = y.groupby(X['color']).mean()
    reference = X['color'].value_counts().idxmax()
    expected = {
        'log_odds': logit(rates),
        'coefficient': logit(rates) - logit(rates[reference]),
        'marginal_effect': rates - rates[reference]}
    for encoding, values in expected.items():
        encoder = LogitEncoder(
            cols = ['color'],
            encoding = encoding,
            C = None,
            cv = None).fit(X, y)
        encoded = encode_levels(encoder, X, 'color')
        np.testing.assert_allclose(
            encoded.sort_index(),
            values.sort_index(),
            atol = 1e-4)


def test_log_odds_do_not_depend_on_the_reference_level() -> None:
    """Without a penalty, the reference level only moves coefficients."""
    X, y = make_data()
    values = {}
    for reference in ('most_frequent', 'first', None):
        encoder = LogitEncoder(
            cols = ['color'],
            C = None,
            cv = None,
            reference = reference).fit(X, y)
        values[reference] = encode_levels(encoder, X, 'color').sort_index()
    np.testing.assert_allclose(values['most_frequent'], values['first'],
                               atol = 1e-4)
    np.testing.assert_allclose(values['most_frequent'], values[None],
                               atol = 1e-4)


@pytest.mark.parametrize('encoding', ['log_odds', 'coefficient',
                                      'marginal_effect'])
@pytest.mark.parametrize('model', ['univariate', 'joint'])
@pytest.mark.parametrize(('C', 'l1_ratio'), [(None, 0.0), (0.5, 0.0),
                                             (0.5, 1.0)])
def test_backends_agree(
    encoding: str,
    model: str,
    C: float | None,
    l1_ratio: float) -> None:
    """sklearn and statsmodels minimize the same objective."""
    X, y = make_data()
    encoded = {}
    for backend in ('sklearn', 'statsmodels'):
        encoder = LogitEncoder(
            encoding = encoding,
            model = model,
            backend = backend,
            C = C,
            l1_ratio = l1_ratio,
            cv = None,
            max_iter = 5000)
        encoded[backend] = encoder.fit(X, y).transform(X)
    pd.testing.assert_frame_equal(
        encoded['sklearn'],
        encoded['statsmodels'],
        atol = 2e-3,
        rtol = 0)


def test_joint_model_matches_statsmodels_logit() -> None:
    """The joint model's estimates and effects match `statsmodels.Logit`."""
    X, y = make_data()
    encoder = LogitEncoder(
        cols = ['color', 'size'],
        model = 'joint',
        encoding = 'coefficient',
        reference = 'first',
        C = None,
        cv = None).fit(X, y)
    exog = sm.add_constant(first_seen_dummies(X[['color', 'size']]))
    results = sm.Logit(y, exog).fit(disp = 0)
    coefficients = encode_levels(encoder, X, 'color')
    for level, value in coefficients.items():
        expected = results.params.get(f'color_{level}', 0.0)
        assert value == pytest.approx(expected, abs = 1e-4)
    # A two-level column has one dummy, so its marginal effect is the same as
    # statsmodels' discrete change for that dummy.
    X_binary = X.assign(size = np.where(X['size'] == 'small', 'small', 'big'))
    exog = sm.add_constant(first_seen_dummies(X_binary[['color', 'size']]))
    effects = sm.Logit(y, exog).fit(disp = 0).get_margeff(
        at = 'overall', method = 'dydx', dummy = True)
    effect = pd.Series(effects.margeff, index = exog.columns[1:])
    encoder = LogitEncoder(
        cols = ['color', 'size'],
        model = 'joint',
        encoding = 'marginal_effect',
        reference = 'first',
        C = None,
        cv = None).fit(X_binary, y)
    encoded = encode_levels(encoder, X_binary, 'size')
    assert encoded['small'] == pytest.approx(effect['size_small'], abs = 1e-4)


def test_penalty_shrinks_rare_levels() -> None:
    """A smaller C pulls a rare level's value toward the reference."""
    X, y = make_data()
    X = X.copy()
    X.loc[:4, 'color'] = 'rare'
    y = y.copy()
    y.loc[:4] = 1
    values = {}
    for C in (None, 1.0, 0.01):
        encoder = LogitEncoder(
            cols = ['color'],
            encoding = 'coefficient',
            C = C,
            cv = None).fit(X, y)
        values[C] = encode_levels(encoder, X, 'color')['rare']
    assert values[None] > values[1.0] > values[0.01] > 0


""" Cross-Fitting """


def test_cross_fitting_prevents_leakage() -> None:
    """A category with no signal does not predict the outcome after fitting."""
    rng = np.random.default_rng(1)
    n_rows = 3000
    X = pd.DataFrame({'id': rng.integers(0, 1000, n_rows).astype(str)})
    y = pd.Series(rng.binomial(1, 0.3, n_rows))
    leaky = LogitEncoder(cv = None, C = None).fit_transform(X, y)
    crossed = LogitEncoder(cv = 5, C = None, random_state = 0).fit_transform(
        X, y)
    assert roc_auc_score(y, leaky['id']) > 0.8
    assert roc_auc_score(y, crossed['id']) < 0.6


def test_cross_fitting_only_with_the_outcome() -> None:
    """`transform` cross-fits only when it is given the outcome."""
    X, y = make_data()
    encoder = LogitEncoder(random_state = 0)
    crossed = encoder.fit_transform(X, y)
    full = encoder.transform(X)
    assert not np.allclose(crossed['color'], full['color'])
    pd.testing.assert_frame_equal(encoder.transform(X, y), crossed)
    assert full['color'].nunique() == 4


def test_parallel_jobs_match_sequential() -> None:
    """Parallel fitting gives the same encodings as sequential fitting."""
    X, y = make_data()
    sequential = LogitEncoder(random_state = 0, n_jobs = 1).fit_transform(
        X, y)
    parallel = LogitEncoder(random_state = 0, n_jobs = 2).fit_transform(X, y)
    pd.testing.assert_frame_equal(sequential, parallel)


def test_small_rare_class_falls_back_to_full_model() -> None:
    """Too few rows of the rarer outcome for two folds skips cross-fitting."""
    X = pd.DataFrame({'color': ['red', 'blue', 'red', 'blue']})
    y = pd.Series([1, 0, 0, 0])
    encoder = LogitEncoder()
    pd.testing.assert_frame_equal(
        encoder.fit_transform(X, y),
        encoder.transform(X))


""" Missing and Unknown Values """


def test_missing_and_unknown_values() -> None:
    """Missing and unknown categories follow the handle options."""
    X, y = make_data()
    X = X.copy()
    X.loc[::10, 'color'] = np.nan
    new = pd.DataFrame({'color': ['purple', np.nan], 'size': ['small'] * 2,
                        'noise': [0.0, 0.0]})
    encoder = LogitEncoder(cv = None).fit(X, y)
    encoded = encoder.transform(new)['color']
    assert encoded.notna().all()
    assert encoded.iloc[1] == pytest.approx(
        encoder.transform(X.iloc[[0]])['color'].iloc[0])
    nan_encoder = LogitEncoder(
        cv = None,
        handle_unknown = 'return_nan',
        handle_missing = 'return_nan').fit(X, y)
    assert nan_encoder.transform(new)['color'].isna().all()
    assert nan_encoder.fit_transform(X, y)['color'].isna().sum() == len(
        X.loc[::10])
    with pytest.raises(ValueError, match = 'Unexpected categories'):
        LogitEncoder(handle_unknown = 'error').fit(X, y).transform(new)
    with pytest.raises(ValueError, match = 'cannot contain null'):
        LogitEncoder(handle_missing = 'error').fit(X, y)
    value_encoder = LogitEncoder(cv = None, handle_unknown = -99.0).fit(X, y)
    assert value_encoder.transform(new)['color'].iloc[0] == -99.0


def test_unknown_value_is_the_prior() -> None:
    """An unknown category gets the average encoded training value."""
    X, y = make_data()
    encoder = LogitEncoder(cv = None).fit(X, y)
    encoded = encoder.transform(X)
    new = X.iloc[[0]].assign(color = 'purple')
    assert encoder.transform(new)['color'].iloc[0] == pytest.approx(
        encoded['color'].mean())


""" Validation """


@pytest.mark.parametrize(('params', 'message'), [
    ({'encoding': 'probability'}, 'encoding must be'),
    ({'model': 'mixed'}, 'model must be'),
    ({'backend': 'r'}, 'backend must be'),
    ({'reference': 'last'}, 'reference must be'),
    ({'C': 0}, 'C must be'),
    ({'l1_ratio': 2}, 'l1_ratio must be'),
    ({'cv': 1}, 'cv must be'),
    ({'max_iter': 0}, 'max_iter must be'),
    ({'handle_unknown': 'ignore'}, 'handle_unknown must be')])
def test_invalid_parameters(params: dict, message: str) -> None:
    """Invalid parameters raise errors when the encoder is fit."""
    X, y = make_data(n_rows = 100)
    with pytest.raises(ValueError, match = message):
        LogitEncoder(**params).fit(X, y)


def test_outcome_needs_two_classes() -> None:
    """An outcome with one class, or no outcome, raises an error."""
    X, y = make_data(n_rows = 100)
    with pytest.raises(ValueError, match = 'at least two classes'):
        LogitEncoder().fit(X, np.zeros(len(y)))
    with pytest.raises(ValueError, match = 'requires y'):
        LogitEncoder().fit(X)
    with pytest.raises(ValueError, match = 'missing values'):
        LogitEncoder().fit(X, y.where(y == 0))


""" Defaults """


def test_default_model_is_joint() -> None:
    """The default model is one logit model with every column."""
    assert LogitEncoder().model == 'joint'


""" Multiclass Outcomes """


def make_multiclass_data(
    n_rows: int = 6000,
    seed: int = 2) -> tuple[pd.DataFrame, pd.Series]:
    """Makes data with a three-class outcome that depends on a color.

    Args:
        n_rows: number of rows.
        seed: random seed.

    Returns:
        The features and an outcome with classes 'no', 'maybe', and 'yes'.

    """
    rng = np.random.default_rng(seed)
    color = rng.choice(['red', 'green', 'blue', 'gold'], size = n_rows)
    size = rng.choice(['small', 'large'], size = n_rows)
    shares = {
        'red': [0.5, 0.2, 0.3],
        'green': [0.6, 0.3, 0.1],
        'blue': [0.4, 0.4, 0.2],
        'gold': [0.7, 0.1, 0.2]}
    outcome = [
        rng.choice(['no', 'maybe', 'yes'], p = shares[value])
        for value in color]
    X = pd.DataFrame({'color': color, 'size': size})
    return X, pd.Series(outcome, name = 'y')


def test_multiclass_columns_and_reference_class() -> None:
    """Each column gets a column per class but the most frequent one."""
    X, y = make_multiclass_data()
    encoder = LogitEncoder(cv = None).fit(X, y)
    assert encoder.reference_class_ == 'no'
    assert list(encoder.modeled_classes_) == ['maybe', 'yes']
    names = ['color_maybe', 'color_yes', 'size_maybe', 'size_yes']
    assert list(encoder.get_feature_names_out()) == names
    assert list(encoder.transform(X).columns) == names
    assert list(encoder.mapping_['color'].columns) == ['maybe', 'yes']


def test_multiclass_unpenalized_values_have_closed_forms() -> None:
    """Without a penalty, a univariate model reproduces the class shares."""
    X, y = make_multiclass_data()
    shares = pd.crosstab(X['color'], y, normalize = 'index')
    reference = X['color'].value_counts().idxmax()
    modeled = ['maybe', 'yes']
    expected = {
        'log_odds': np.log(shares[modeled].div(shares['no'], axis = 0)),
        'marginal_effect': shares[modeled] - shares.loc[reference, modeled]}
    for encoding, values in expected.items():
        encoder = LogitEncoder(
            cols = ['color'],
            encoding = encoding,
            C = None,
            cv = None).fit(X, y)
        for level in values.index:
            row = X.iloc[[0]].assign(color = level)
            encoded = encoder.transform(row)
            np.testing.assert_allclose(
                encoded[['color_maybe', 'color_yes']].to_numpy()[0],
                values.loc[level].to_numpy(),
                atol = 1e-4)


def test_multiclass_backends_agree() -> None:
    """sklearn and statsmodels give the same multiclass encodings."""
    X, y = make_multiclass_data(n_rows = 2000)
    encoded = [
        LogitEncoder(backend = backend, cv = None, max_iter = 5000)
        .fit(X, y).transform(X)
        for backend in ('sklearn', 'statsmodels')]
    pd.testing.assert_frame_equal(*encoded, atol = 2e-3, rtol = 0)


def test_multiclass_cross_fitting_and_pipeline() -> None:
    """A multiclass encoder cross-fits and works in a pipeline."""
    X, y = make_multiclass_data(n_rows = 2000)
    encoder = LogitEncoder(random_state = 0)
    crossed = encoder.fit_transform(X, y)
    assert not np.allclose(crossed, encoder.transform(X))
    pipeline = make_pipeline(LogitEncoder(), LogisticRegression())
    assert cross_val_score(pipeline, X, y, cv = 3).mean() > 0.4


""" Uncertainty """


def test_uncertainty_columns_and_counts() -> None:
    """Uncertainty adds standard error and count columns."""
    X, y = make_data()
    encoder = LogitEncoder(
        cols = ['color', 'size'],
        return_uncertainty = True,
        cv = None).fit(X, y)
    names = [
        'color', 'color_se', 'color_count',
        'size', 'size_se', 'size_count', 'noise']
    assert list(encoder.get_feature_names_out()) == names
    encoded = encoder.transform(X)
    counts = X['color'].map(X['color'].value_counts())
    np.testing.assert_array_equal(encoded['color_count'], counts)
    assert (encoded['color_se'] > 0).all()
    new = X.iloc[[0]].assign(color = 'purple')
    unknown = encoder.transform(new)
    assert unknown['color_count'].iloc[0] == 0
    assert unknown['color_se'].iloc[0] > encoded['color_se'].max()


@pytest.mark.parametrize('encoding', ['coefficient', 'log_odds'])
def test_univariate_errors_match_statsmodels(encoding: str) -> None:
    """Unpenalized univariate errors equal statsmodels' standard errors."""
    X, y = make_data()
    encoder = LogitEncoder(
        cols = ['color'],
        model = 'univariate',
        encoding = encoding,
        reference = 'first',
        C = None,
        cv = None,
        return_uncertainty = True).fit(X, y)
    exog = sm.add_constant(first_seen_dummies(X[['color']]))
    covariance = sm.Logit(y, exog).fit(disp = 0).cov_params()
    for level in X['color'].unique():
        row = X.iloc[[0]].assign(color = level)
        error = encoder.transform(row)['color_se'].iloc[0]
        name = f'color_{level}'
        terms = [name] if name in exog.columns else []
        if encoding == 'log_odds':
            terms = ['const', *terms]
        expected = (
            np.sqrt(covariance.loc[terms, terms].to_numpy().sum())
            if terms else 0.0)
        assert error == pytest.approx(expected, rel = 1e-3, abs = 1e-6)


def test_marginal_effect_errors_are_finite() -> None:
    """Marginal effects get finite, non-negative standard errors."""
    X, y = make_multiclass_data(n_rows = 2000)
    encoded = LogitEncoder(
        encoding = 'marginal_effect',
        return_uncertainty = True,
        cv = None).fit(X, y).transform(X)
    errors = encoded.filter(like = '_se').to_numpy()
    assert np.isfinite(errors).all()
    assert (errors >= 0).all()


""" Interactions """


def test_interactions_match_a_joined_column() -> None:
    """An interaction is encoded like a column of the joined values."""
    X, y = make_data()
    encoder = LogitEncoder(
        cols = [],
        interactions = [('color', 'size')],
        cv = None).fit(X, y)
    assert encoder.interaction_cols_ == ['color|size']
    assert list(encoder.get_feature_names_out()) == [
        'color', 'size', 'noise', 'color|size']
    joined = X.assign(both = X['color'] + '|' + X['size'])
    expected = LogitEncoder(cols = ['both'], cv = None).fit(joined, y)
    np.testing.assert_allclose(
        encoder.transform(X)['color|size'],
        expected.transform(joined)['both'])


def test_interactions_with_missing_values_and_names() -> None:
    """A missing member makes the interaction missing; names follow X."""
    X, y = make_data()
    X = X.copy()
    X.loc[:9, 'size'] = np.nan
    encoder = LogitEncoder(
        interactions = [('color', 'size')],
        handle_missing = 'return_nan',
        cv = None).fit(X, y)
    encoded = encoder.transform(X)
    assert encoded['color|size'].iloc[:10].isna().all()
    assert encoded['color|size'].iloc[10:].notna().all()
    array_encoder = LogitEncoder(
        cols = [0, 1],
        interactions = [(0, 1)],
        cv = None).fit(X.to_numpy(), y)
    assert list(array_encoder.get_feature_names_out()) == [
        'x0', 'x1', 'x2', 'x0|x1']
    names = array_encoder.get_feature_names_out(['a', 'b', 'c'])
    assert list(names) == ['a', 'b', 'c', 'a|b']


@pytest.mark.parametrize(('interactions', 'message'), [
    ([('color',)], 'at least two'),
    (['color'], 'at least two'),
    ([('color', 'shape')], 'does not contain'),
    ([('color', 'size'), ('color', 'size')], 'already a column')])
def test_invalid_interactions(interactions: list, message: str) -> None:
    """Invalid interactions raise errors when the encoder is fit."""
    X, y = make_data(n_rows = 100)
    with pytest.raises(ValueError, match = message):
        LogitEncoder(interactions = interactions).fit(X, y)
