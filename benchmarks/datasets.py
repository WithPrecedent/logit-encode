"""Binary classification datasets with categorical features, from OpenML.

The datasets are downloaded once with `sklearn.datasets.fetch_openml`,
cleaned, and cached as parquet files in `DATA_FOLDER` (which git ignores).
They range from a few hundred rows with a handful of categories per column to
tens of thousands of rows with thousands of categories per column, since
encoders differ most on columns with many rare categories.

Contents:
    DATA_FOLDER: where downloaded and cleaned datasets are cached.
    DatasetSpec: how to download and clean one dataset.
    Dataset: a cleaned dataset ready for benchmarking.
    DATASETS: the benchmark datasets.
    load_dataset: downloads (or reads the cache of) and cleans a dataset.

"""

from __future__ import annotations

import dataclasses
import pathlib
import warnings

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

DATA_FOLDER: pathlib.Path = pathlib.Path(__file__).parent / 'data'

_TARGET: str = '__target__'


@dataclasses.dataclass(frozen = True)
class DatasetSpec:
    """How to download and clean one dataset.

    Args:
        name: short name of the dataset.
        data_id: OpenML dataset id.
        description: one-line description for the documentation.
        categorical: columns stored as numbers that are categories.
        numeric: columns stored as text that are numbers.
        drop: columns to drop, such as row identifiers.

    """

    name: str
    data_id: int
    description: str
    categorical: tuple[str, ...] = ()
    numeric: tuple[str, ...] = ()
    drop: tuple[str, ...] = ()


@dataclasses.dataclass
class Dataset:
    """A cleaned dataset ready for benchmarking.

    Args:
        spec: how the dataset was downloaded and cleaned.
        X: features. Categorical columns hold strings and missing values.
        y: outcome, with 1 for the rarer class.
        categorical: names of the categorical columns.
        n_rows_full: number of rows before subsampling.

    """

    spec: DatasetSpec
    X: pd.DataFrame
    y: np.ndarray
    categorical: list[str]
    n_rows_full: int

    """ Properties """

    @property
    def levels(self) -> list[int]:
        """Returns the number of categories in each categorical column.

        Returns:
            The number of distinct values (counting missing values as one)
            of each categorical column.

        """
        return [
            int(self.X[column].nunique(dropna = False))
            for column in self.categorical]


DATASETS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        name = 'tic-tac-toe',
        data_id = 50,
        description = 'Endgame boards; 9 three-level columns'),
    DatasetSpec(
        name = 'credit-approval',
        data_id = 29,
        description = 'Credit card applications'),
    DatasetSpec(
        name = 'credit-g',
        data_id = 31,
        description = 'German credit risk'),
    DatasetSpec(
        name = 'dresses-sales',
        data_id = 23381,
        description = 'Dress attributes and sales'),
    DatasetSpec(
        name = 'colic',
        data_id = 25,
        description = 'Horse colic surgery'),
    DatasetSpec(
        name = 'churn',
        data_id = 40701,
        description = 'Telecom churn, with state as a category',
        categorical = ('state', 'area_code'),
        drop = ('phone_number',)),
    DatasetSpec(
        name = 'telco-churn',
        data_id = 42178,
        description = 'IBM telco customer churn',
        numeric = ('TotalCharges',)),
    DatasetSpec(
        name = 'speed-dating',
        data_id = 40536,
        description = 'Speed dating matches; 61 categorical columns'),
    DatasetSpec(
        name = 'adult',
        data_id = 1590,
        description = 'Census income above $50,000'),
    DatasetSpec(
        name = 'bank-marketing',
        data_id = 1461,
        description = 'Term deposit subscriptions'),
    DatasetSpec(
        name = 'amazon',
        data_id = 4135,
        description = 'Amazon employee access; thousands of IDs per column'),
    DatasetSpec(
        name = 'kick',
        data_id = 41162,
        description = 'Bad used-car purchases; up to 1,063 models'),
    DatasetSpec(
        name = 'kdd-upselling',
        data_id = 1114,
        description = 'KDD Cup 2009 upselling; 38 columns, up to 15,415 '
                      'categories'))


""" Public Functions """


def load_dataset(
    spec: DatasetSpec,
    max_rows: int | None = 20_000,
    seed: int = 0) -> Dataset:
    """Downloads (or reads the cache of) and cleans a dataset.

    Args:
        spec: dataset to load.
        max_rows: largest number of rows to keep. Larger datasets are
            subsampled, stratified by the outcome. None keeps every row.
        seed: random seed for subsampling.

    Returns:
        The cleaned dataset.

    """
    DATA_FOLDER.mkdir(parents = True, exist_ok = True)
    cache = DATA_FOLDER / f'{spec.name}.parquet'
    if cache.exists():
        frame = pd.read_parquet(cache)
    else:
        frame = _download(spec)
        frame.to_parquet(cache)
    n_rows_full = len(frame)
    if max_rows is not None and len(frame) > max_rows:
        frame, _ = train_test_split(
            frame,
            train_size = max_rows,
            stratify = frame[_TARGET],
            random_state = seed)
    frame = frame.reset_index(drop = True)
    y = frame.pop(_TARGET).to_numpy(dtype = np.int64)
    # Parquet files bring text back as pandas' string type, so categorical
    # columns are turned back into objects, which every encoder accepts.
    categorical = [
        column for column in frame.columns
        if not pd.api.types.is_numeric_dtype(frame[column])]
    for column in categorical:
        values = frame[column].astype(object)
        values[frame[column].isna().to_numpy()] = np.nan
        frame[column] = values
    return Dataset(
        spec = spec,
        X = frame,
        y = y,
        categorical = categorical,
        n_rows_full = n_rows_full)


""" Private Functions """


def _download(spec: DatasetSpec) -> pd.DataFrame:
    """Downloads a dataset from OpenML and cleans it.

    sklearn's pandas parser for ARFF files fails on numeric category labels
    with pandas 3, so the bundled liac-arff parser is used.

    Args:
        spec: dataset to download.

    Returns:
        The features, with categorical columns as strings (and missing
        values), numeric columns as floats, and the outcome (1 for the rarer
        class) in the `_TARGET` column.

    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        bunch = fetch_openml(
            data_id = spec.data_id,
            as_frame = True,
            data_home = DATA_FOLDER / 'openml',
            parser = 'liac-arff')
    X = bunch.data.drop(columns = list(spec.drop))
    for column in spec.numeric:
        X[column] = pd.to_numeric(X[column], errors = 'coerce')
    for column in X.columns:
        series = X[column]
        is_text = (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or pd.api.types.is_bool_dtype(series))
        if column in spec.categorical or is_text:
            strings = series.astype(str).astype(object)
            strings[series.isna().to_numpy()] = np.nan
            X[column] = strings
        else:
            X[column] = pd.to_numeric(series, errors = 'coerce').astype(float)
    X = X.loc[:, X.notna().any()]
    target = bunch.target.astype(str)
    rarer = target.value_counts().idxmin()
    X[_TARGET] = (target == rarer).astype(np.int64).to_numpy()
    return X
