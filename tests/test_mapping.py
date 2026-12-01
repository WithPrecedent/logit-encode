"""Tests of `LogitEncoder.get_mapping` and `LogitEncoder.inverse_transform`."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from logit_encode import LogitEncoder


def make_data(
    n_rows: int = 600,
    seed: int = 0,
    classes: int = 2) -> tuple[pd.DataFrame, pd.Series]:
    """Makes data with two categorical columns and a numeric column.

    Args:
        n_rows: number of rows.
        seed: random seed.
        classes: number of outcome classes.

    Returns:
        The features and an outcome.

    """
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        'color': rng.choice(['red', 'green', 'blue', 'gold'], n_rows),
        'size': rng.choice(['small', 'large', 'medium'], n_rows),
        'price': rng.normal(size = n_rows)})
    shift = (X['color'] == 'red').to_numpy() + rng.normal(size = n_rows)
    if classes == 2:  # noqa: PLR2004
        y = pd.Series((shift > 0.5).astype(int))
    else:
        y = pd.Series(np.digitize(shift, [0.0, 1.0])).map(
            dict(enumerate(['no', 'maybe', 'yes'])))
    return X, y


""" get_mapping """


def test_mapping_tables_match_transform() -> None:
    """Each table row is what `transform` gives that category."""
    X, y = make_data()
    encoder = LogitEncoder(cv = None).fit(X, y)
    tables = encoder.get_mapping()
    assert list(tables) == ['color', 'size']
    table = tables['color']
    assert list(table.columns) == ['color']
    assert table.index.name == 'category'
    assert set(table.index) >= {'red', 'green', 'blue', 'gold'}
    for category in ('red', 'green', 'blue', 'gold'):
        row = X.iloc[[0]].assign(color = category)
        assert encoder.transform(row)['color'].iloc[0] == pytest.approx(
            table.loc[category, 'color'])


def test_mapping_special_rows() -> None:
    """Unknown and unseen-missing rows hold their encodings."""
    X, y = make_data()
    encoder = LogitEncoder(cols = ['color'], cv = None).fit(X, y)
    table = encoder.get_mapping('color')
    assert list(table.index[-2:]) == ['<missing>', '<unknown>']
    new = X.iloc[[0, 1]].assign(color = ['purple', np.nan])
    encoded = encoder.transform(new)['color']
    assert encoded.iloc[0] == pytest.approx(table.loc['<unknown>', 'color'])
    assert encoded.iloc[1] == pytest.approx(table.loc['<missing>', 'color'])


def test_mapping_with_missing_values_seen_in_fitting() -> None:
    """A missing value seen in fitting is a category of its own."""
    X, y = make_data()
    X.loc[::7, 'color'] = np.nan
    table = LogitEncoder(cols = ['color'], cv = None).fit(X, y).get_mapping(
        'color')
    assert table.index.isna().sum() == 1
    assert '<missing>' not in table.index


@pytest.mark.parametrize(('option', 'label'), [
    ('handle_unknown', '<unknown>'),
    ('handle_missing', '<missing>')])
def test_mapping_without_special_rows_for_errors(
    option: str,
    label: str) -> None:
    """With 'error', there is no row for the category that raises."""
    X, y = make_data()
    table = LogitEncoder(cols = ['color'], cv = None, **{option: 'error'}).fit(
        X, y).get_mapping('color')
    assert label not in table.index


def test_mapping_return_nan_rows() -> None:
    """With 'return_nan', the special rows hold missing values."""
    X, y = make_data()
    table = LogitEncoder(
        cols = ['color'],
        cv = None,
        handle_unknown = 'return_nan',
        handle_missing = 'return_nan').fit(X, y).get_mapping('color')
    assert table.loc[['<missing>', '<unknown>']].isna().all().all()


def test_mapping_multiclass_and_uncertainty() -> None:
    """Tables have the same columns as the transformed output."""
    X, y = make_data(classes = 3)
    encoder = LogitEncoder(
        cols = ['color'],
        cv = None,
        return_uncertainty = True).fit(X, y)
    table = encoder.get_mapping('color')
    outputs = [
        name for name in encoder.get_feature_names_out()
        if str(name).startswith('color')]
    assert list(table.columns) == outputs
    assert table.loc['<unknown>', 'color_count'] == 0
    counts = X['color'].value_counts()
    for category, count in counts.items():
        assert table.loc[category, 'color_count'] == count


def test_mapping_of_combined_columns() -> None:
    """Interactions and composite columns have tables too."""
    X, y = make_data()
    encoder = LogitEncoder(
        cols = [],
        interactions = [('color', 'size')],
        cv = None).fit(X, y)
    table = encoder.get_mapping('color|size')
    assert 'red|small' in table.index


def test_mapping_unknown_column() -> None:
    """Asking for a column that is not encoded raises a KeyError."""
    X, y = make_data()
    encoder = LogitEncoder(cols = ['color'], cv = None).fit(X, y)
    with pytest.raises(KeyError, match = 'not an encoded column'):
        encoder.get_mapping('price')


""" inverse_transform """


@pytest.mark.parametrize('classes', [2, 3])
@pytest.mark.parametrize('uncertainty', [False, True])
def test_inverse_round_trip(classes: int, uncertainty: bool) -> None:
    """Transformed data converts back to the original categories."""
    X, y = make_data(classes = classes)
    encoder = LogitEncoder(
        cv = None,
        return_uncertainty = uncertainty).fit(X, y)
    recovered = encoder.inverse_transform(encoder.transform(X))
    pd.testing.assert_frame_equal(recovered, X, check_dtype = False)


def test_inverse_round_trip_with_arrays() -> None:
    """Arrays in and out work, positionally."""
    X, y = make_data()
    encoder = LogitEncoder(cv = None, return_df = False).fit(X, y)
    encoded = encoder.transform(X)
    assert isinstance(encoded, np.ndarray)
    recovered = encoder.inverse_transform(encoded)
    assert isinstance(recovered, np.ndarray)
    np.testing.assert_array_equal(recovered[:, 0], X['color'].to_numpy())


def test_inverse_restores_dtypes() -> None:
    """Recovered columns get back their dtypes from fitting."""
    X, y = make_data()
    X = X.assign(
        size = X['size'].astype('category'),
        code = np.arange(len(X)) % 4)
    encoder = LogitEncoder(cols = ['size', 'code'], cv = None).fit(X, y)
    recovered = encoder.inverse_transform(encoder.transform(X))
    assert isinstance(recovered['size'].dtype, pd.CategoricalDtype)
    assert recovered['code'].dtype == X['code'].dtype
    pd.testing.assert_series_equal(recovered['code'], X['code'])


def test_inverse_after_float32_round_trip() -> None:
    """Values rounded to float32 still match their categories."""
    X, y = make_data()
    encoder = LogitEncoder(cols = ['color'], cv = None).fit(X, y)
    encoded = encoder.transform(X)
    encoded['color'] = encoded['color'].astype(np.float32)
    recovered = encoder.inverse_transform(encoded)
    assert recovered['color'].equals(X['color'])


def test_inverse_of_missing_values() -> None:
    """A missing category comes back missing, without a warning."""
    X, y = make_data()
    X.loc[::5, 'color'] = np.nan
    encoder = LogitEncoder(
        cols = ['color'],
        cv = None,
        handle_missing = 'return_nan').fit(X, y)
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter('always')
        recovered = encoder.inverse_transform(encoder.transform(X))
    assert not [
        warning for warning in caught if 'category' in str(warning.message)]
    assert recovered['color'].isna().equals(X['color'].isna())


def test_inverse_warns_about_unknown_and_cross_fitted_values() -> None:
    """Values that match no category become missing, with a warning."""
    X, y = make_data()
    encoder = LogitEncoder(cols = ['color'], random_state = 0)
    crossed = encoder.fit_transform(X, y)
    with pytest.warns(UserWarning, match = 'match no category'):
        recovered = encoder.inverse_transform(crossed)
    assert recovered['color'].isna().any()
    new = X.iloc[[0]].assign(color = 'purple')
    with pytest.warns(UserWarning, match = 'match no category'):
        recovered = encoder.inverse_transform(encoder.transform(new))
    assert recovered['color'].isna().all()


def test_inverse_warns_about_tied_categories() -> None:
    """Categories with the same value cannot be told apart."""
    # 'b' and 'd' have the same rows, so their coefficients are identical.
    X = pd.DataFrame({'color': ['a', 'b', 'c', 'd'] * 50})
    y = pd.Series([1, 0, 1, 0] * 50)
    encoder = LogitEncoder(cv = None).fit(X, y)
    with pytest.warns(UserWarning, match = 'more than one category'):
        recovered = encoder.inverse_transform(encoder.transform(X))
    tied = X['color'].isin(['b', 'd'])
    assert recovered['color'][tied].isna().all()
    assert recovered['color'][~tied].notna().all()


def test_inverse_of_lumped_categories() -> None:
    """Categories lumped by `min_group_size` come back as their group."""
    X, y = make_data()
    X.loc[:5, 'color'] = ['rare1', 'rare2', 'rare3', 'rare1', 'rare2', 'rare3']
    encoder = LogitEncoder(
        cols = ['color'],
        cv = None,
        min_group_size = 3,
        min_group_name = 'other').fit(X, y)
    recovered = encoder.inverse_transform(encoder.transform(X))
    assert set(recovered['color'].iloc[:6]) == {'other'}


@pytest.mark.parametrize('keep', [False, True])
def test_inverse_of_composite_members(keep: bool) -> None:
    """Composite members are recovered, from the composite if dropped."""
    X, y = make_data()
    encoder = LogitEncoder(
        cols = [],
        composite_cols = [('color', 'size')],
        keep_components = keep,
        cv = None).fit(X, y)
    encoded = encoder.transform(X)
    assert ('color' in encoded.columns) == keep
    recovered = encoder.inverse_transform(encoded)
    pd.testing.assert_frame_equal(recovered, X, check_dtype = False)


def test_inverse_rejects_dropped_columns() -> None:
    """Values dropped by `drop_invariant` cannot be recovered."""
    X, y = make_data()
    X = X.assign(constant = 'same')
    encoder = LogitEncoder(cv = None, drop_invariant = True).fit(X, y)
    with pytest.raises(ValueError, match = 'drop_invariant'):
        encoder.inverse_transform(encoder.transform(X))


def test_inverse_rejects_wrong_columns() -> None:
    """Input without the transformed columns raises an error."""
    X, y = make_data()
    encoder = LogitEncoder(cv = None).fit(X, y)
    encoded = encoder.transform(X)
    with pytest.raises(ValueError, match = 'missing the transformed'):
        encoder.inverse_transform(encoded.drop(columns = 'color'))
    with pytest.raises(ValueError, match = 'columns that transform returns'):
        encoder.inverse_transform(encoded.to_numpy()[:, :2])


def test_inverse_needs_a_fitted_encoder() -> None:
    """An unfitted encoder cannot convert values back."""
    from sklearn.exceptions import NotFittedError  # noqa: PLC0415

    with pytest.raises(NotFittedError):
        LogitEncoder().inverse_transform(np.zeros((2, 1)))
