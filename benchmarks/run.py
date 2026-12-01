"""Runs the benchmarks and saves the scores.

For each dataset, the rows are split into stratified folds. For each fold
and encoder, the encoder is fit on the other folds (with `fit_transform`, so
supervised encoders encode the training rows the way they are meant to) and
then encodes the held-out fold. Three classifiers are fit on the encoded
training rows and scored on the held-out fold by the area under the ROC
curve (AUC) and log loss:

* `LogisticRegression` (after median imputation and standardization),
* `HistGradientBoostingClassifier`, and
* `RandomForestClassifier` (with 100 trees).

Every encoder sees the same folds, and the scores of each dataset are saved
to `RESULTS_FOLDER/<dataset>.csv`, so datasets can be rerun one at a time.

    uv run --group benchmarks python -m benchmarks.run --help

Contents:
    RESULTS_FOLDER: where the scores are saved.
    CLASSIFIERS: the classifiers fit on the encoded data.
    run_fold: scores one encoder on one fold of a dataset.
    run_dataset: scores every encoder on every fold of a dataset.
    main: runs the benchmarks from the command line.

"""

from __future__ import annotations

import argparse
import pathlib
import time
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmarks import datasets, encoders

RESULTS_FOLDER: pathlib.Path = pathlib.Path(__file__).parent / 'results'


def _logistic_regression() -> Pipeline:
    """Makes the logistic regression classifier.

    Returns:
        A pipeline that imputes medians, standardizes, and fits the model.

    """
    return make_pipeline(
        SimpleImputer(strategy = 'median', keep_empty_features = True),
        StandardScaler(),
        LogisticRegression(max_iter = 2000))


def _gradient_boosting() -> Pipeline:
    """Makes the histogram gradient boosting classifier.

    Returns:
        A pipeline with the classifier, which handles missing values itself.

    """
    return make_pipeline(HistGradientBoostingClassifier(random_state = 0))


def _random_forest() -> Pipeline:
    """Makes the random forest classifier.

    Returns:
        A pipeline that imputes medians and fits the forest.

    """
    return make_pipeline(
        SimpleImputer(strategy = 'median', keep_empty_features = True),
        RandomForestClassifier(
            n_estimators = 100,
            random_state = 0,
            n_jobs = 1))


CLASSIFIERS: dict[str, Callable[[], Pipeline]] = {
    'LogisticRegression': _logistic_regression,
    'HistGradientBoosting': _gradient_boosting,
    'RandomForest': _random_forest}


""" Public Functions """


def run_fold(
    *,
    X: pd.DataFrame,
    y: np.ndarray,
    categorical: list[str],
    train: np.ndarray,
    test: np.ndarray,
    encoder: encoders.EncoderSpec,
    fold: int) -> list[dict[str, Any]]:
    """Scores one encoder on one fold of a dataset.

    Args:
        X: features of the dataset.
        y: outcome of the dataset.
        categorical: categorical columns of `X`.
        train: indices of the training rows.
        test: indices of the held-out rows.
        encoder: encoder to score.
        fold: number of the fold, for the results.

    Returns:
        One result row for each classifier, with status 'ok' and the scores,
        or status 'error' and the error message.

    """
    base = {'encoder': encoder.name, 'family': encoder.family, 'fold': fold}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            start = time.perf_counter()
            transformer = encoder.build(categorical)
            encoded_train = _to_numeric(
                transformer.fit_transform(X.iloc[train], y[train]))
            encoded_test = _to_numeric(transformer.transform(X.iloc[test]))
            encode_seconds = time.perf_counter() - start
        except Exception as error:  # noqa: BLE001
            return [
                {**base, 'classifier': name, 'status': 'error',
                 'message': f'{type(error).__name__}: {error}'[:300]}
                for name in CLASSIFIERS]
        rows = []
        for name, make_classifier in CLASSIFIERS.items():
            row = {
                **base,
                'classifier': name,
                'n_features_out': encoded_train.shape[1],
                'encode_seconds': encode_seconds}
            try:
                start = time.perf_counter()
                classifier = make_classifier().fit(encoded_train, y[train])
                probabilities = classifier.predict_proba(encoded_test)[:, 1]
                row.update(
                    status = 'ok',
                    auc = roc_auc_score(y[test], probabilities),
                    log_loss = log_loss(y[test], probabilities),
                    fit_seconds = time.perf_counter() - start)
            except Exception as error:  # noqa: BLE001
                row.update(
                    status = 'error',
                    message = f'{type(error).__name__}: {error}'[:300])
            rows.append(row)
    return rows


def run_dataset(
    spec: datasets.DatasetSpec,
    encoder_specs: list[encoders.EncoderSpec],
    *,
    n_folds: int = 5,
    max_rows: int | None = 20_000,
    n_jobs: int = -1,
    seed: int = 0) -> pd.DataFrame:
    """Scores every encoder on every fold of a dataset.

    Args:
        spec: dataset to score the encoders on.
        encoder_specs: encoders to score.
        n_folds: number of cross-validation folds.
        max_rows: largest number of rows to use from the dataset.
        n_jobs: number of parallel jobs, as in joblib.
        seed: random seed for subsampling and the folds.

    Returns:
        One row for each encoder, fold, and classifier (or one row for each
        skipped encoder and classifier).

    """
    data = datasets.load_dataset(spec, max_rows = max_rows, seed = seed)
    folds = list(StratifiedKFold(
        n_splits = n_folds,
        shuffle = True,
        random_state = seed).split(data.X, data.y))
    rows: list[dict[str, Any]] = []
    runnable = []
    for encoder in encoder_specs:
        reason = encoder.skip(data.levels)
        if reason is None:
            runnable.append(encoder)
            continue
        rows.extend(
            {'encoder': encoder.name, 'family': encoder.family,
             'classifier': name, 'status': 'skipped', 'message': reason}
            for name in CLASSIFIERS)
    results = Parallel(n_jobs = n_jobs, return_as = 'generator_unordered')(
        delayed(run_fold)(
            X = data.X,
            y = data.y,
            categorical = data.categorical,
            train = train,
            test = test,
            encoder = encoder,
            fold = fold)
        for encoder in runnable
        for fold, (train, test) in enumerate(folds))
    for result in results:
        rows.extend(result)
    frame = pd.DataFrame(rows)
    frame.insert(0, 'dataset', spec.name)
    frame['n_rows'] = len(data.X)
    frame['n_rows_full'] = data.n_rows_full
    frame['n_categorical'] = len(data.categorical)
    frame['max_levels'] = max(data.levels, default = 0)
    frame['total_levels'] = sum(data.levels)
    return frame.sort_values(['encoder', 'classifier', 'fold'])


def main(argv: list[str] | None = None) -> None:
    """Runs the benchmarks from the command line.

    Args:
        argv: command line arguments, or None to read them from `sys.argv`.

    """
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument(
        '--datasets', nargs = '*',
        help = 'names of the datasets to run (default: all)')
    parser.add_argument(
        '--encoders', nargs = '*',
        help = 'names (or parts of names) of the encoders to run '
               '(default: all)')
    parser.add_argument('--folds', type = int, default = 5)
    parser.add_argument('--max-rows', type = int, default = 20_000)
    parser.add_argument('--n-jobs', type = int, default = -1)
    parser.add_argument('--seed', type = int, default = 0)
    args = parser.parse_args(argv)
    specs = [
        spec for spec in datasets.DATASETS
        if not args.datasets or spec.name in args.datasets]
    encoder_specs = [
        encoder for encoder in encoders.ENCODERS
        if not args.encoders
        or any(part in encoder.name for part in args.encoders)]
    RESULTS_FOLDER.mkdir(parents = True, exist_ok = True)
    for spec in specs:
        start = time.perf_counter()
        frame = run_dataset(
            spec,
            encoder_specs,
            n_folds = args.folds,
            max_rows = args.max_rows,
            n_jobs = args.n_jobs,
            seed = args.seed)
        path = RESULTS_FOLDER / f'{spec.name}.csv'
        if args.encoders and path.exists():
            # Keeps the saved scores of the encoders that were not rerun.
            saved = pd.read_csv(path)
            saved = saved[~saved['encoder'].isin(frame['encoder'])]
            frame = pd.concat([saved, frame], ignore_index = True)
        frame.to_csv(path, index = False)
        counts = frame.groupby('status').size().to_dict()
        print(  # noqa: T201
            f'{spec.name}: {counts} in {time.perf_counter() - start:.0f}s')


""" Private Functions """


def _to_numeric(encoded: Any) -> np.ndarray:
    """Converts an encoder's output to a float array.

    Args:
        encoded: encoded data, as a DataFrame or array.

    Returns:
        The data as a float64 array.

    """
    return np.asarray(encoded, dtype = np.float64)


if __name__ == '__main__':
    main()
