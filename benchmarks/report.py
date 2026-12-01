"""Turns the benchmark scores into the documentation's tables.

The tables replace everything between `START_MARKER` and `END_MARKER` in
`DOCS_PAGE`, so the hand-written text around them is kept.

    uv run --group benchmarks python -m benchmarks.report

Contents:
    DOCS_PAGE: the documentation page with the results.
    START_MARKER: marks the start of the generated tables.
    END_MARKER: marks the end of the generated tables.
    load_results: reads every dataset's scores.
    build_report: makes the Markdown tables from the scores.
    main: writes the tables into the documentation page.

"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

from benchmarks import datasets, run

DOCS_PAGE: pathlib.Path = (
    pathlib.Path(__file__).parent.parent / 'docs' / 'benchmarks.md')
START_MARKER: str = '<!-- benchmark results start -->'
END_MARKER: str = '<!-- benchmark results end -->'

_CLASSIFIER_NAMES: dict[str, str] = {
    'LogisticRegression': 'Logistic regression',
    'HistGradientBoosting': 'Gradient boosting',
    'RandomForest': 'Random forest'}
_FAMILY_NAMES: dict[str, str] = {
    'logit_encode': 'logit-encode',
    'category_encoders': 'category_encoders',
    'sklearn': 'scikit-learn'}


""" Public Functions """


def load_results(folder: pathlib.Path = run.RESULTS_FOLDER) -> pd.DataFrame:
    """Reads every dataset's scores.

    Args:
        folder: folder with one CSV file of scores per dataset.

    Returns:
        The scores of every dataset, in the order of `datasets.DATASETS`.

    """
    frames = [pd.read_csv(path) for path in sorted(folder.glob('*.csv'))]
    results = pd.concat(frames, ignore_index = True)
    order = [spec.name for spec in datasets.DATASETS]
    results['dataset'] = pd.Categorical(
        results['dataset'],
        categories = [name for name in order
                      if name in set(results['dataset'])],
        ordered = True)
    return results


def build_report(results: pd.DataFrame) -> str:
    """Makes the Markdown tables from the scores.

    Args:
        results: scores from `load_results`.

    Returns:
        The Markdown text of the tables.

    """
    auc = _mean_scores(results, 'auc')
    ranks = _ranks(auc)
    sections = [
        _datasets_table(results),
        _overall_table(results, auc, ranks),
        _like_for_like_table(auc),
        _logit_settings_table(ranks),
        _uncertainty_table(auc),
        _head_to_head_table(auc)]
    for classifier in _CLASSIFIER_NAMES:
        sections.append(_auc_table(auc, ranks, classifier))
    sections.append(_skipped_table(results))
    return '\n\n'.join(sections)


def main() -> None:
    """Writes the tables into the documentation page."""
    report = build_report(load_results())
    page = DOCS_PAGE.read_text(encoding = 'utf-8')
    before, rest = page.split(START_MARKER)
    _, after = rest.split(END_MARKER)
    DOCS_PAGE.write_text(
        f'{before}{START_MARKER}\n\n{report}\n\n{END_MARKER}{after}',
        encoding = 'utf-8')
    print(f'Wrote the tables to {DOCS_PAGE}')  # noqa: T201


""" Private Functions """


def _auc_table(
    auc: pd.DataFrame,
    ranks: pd.DataFrame,
    classifier: str) -> str:
    """Makes the table of each encoder's AUC on each dataset.

    Args:
        auc: mean AUC by dataset, encoder, and classifier.
        ranks: rank by dataset, encoder, and classifier.
        classifier: classifier to show.

    Returns:
        A Markdown section with the encoders as rows (best mean rank first),
        the datasets as columns, and the best AUC of each dataset in bold.

    """
    scores = auc[auc['classifier'] == classifier].pivot_table(
        index = 'encoder',
        columns = 'dataset',
        values = 'value',
        aggfunc = 'first',
        dropna = False,
        observed = True)
    order = (
        ranks[ranks['classifier'] == classifier]
        .groupby('encoder')['rank'].mean().sort_values())
    scores = scores.reindex(order.index)
    best = scores.max()
    table = scores.apply(
        lambda column: column.map(
            lambda value, top = best[column.name]: _format_auc(value, top)))
    table.insert(0, 'Mean rank', order.map('{:.1f}'.format))
    table.index = [f'`{name}`' for name in table.index]
    title = _CLASSIFIER_NAMES[classifier]
    return (
        f'### AUC with {title.lower()}\n\n'
        f'Mean AUC over the folds. The best on each dataset is in bold, and '
        f'"—" marks a skipped run.\n\n'
        f'{table.to_markdown(colalign = ["left"] * (table.shape[1] + 1))}')


def _datasets_table(results: pd.DataFrame) -> str:
    """Makes the table that describes the datasets.

    Args:
        results: scores from `load_results`.

    Returns:
        A Markdown section with one row per dataset.

    """
    specs = {spec.name: spec for spec in datasets.DATASETS}
    first = results.drop_duplicates('dataset').set_index('dataset')
    rows = []
    for name, row in first.iterrows():
        spec = specs[str(name)]
        link = f'https://www.openml.org/d/{spec.data_id}'
        rows.append({
            'Dataset': f'[{name}]({link})',
            'Description': spec.description,
            'Rows used': f'{int(row["n_rows"]):,}',
            'Rows': f'{int(row["n_rows_full"]):,}',
            'Categorical columns': int(row['n_categorical']),
            'Most categories': f'{int(row["max_levels"]):,}',
            'All categories': f'{int(row["total_levels"]):,}'})
    table = pd.DataFrame(rows).to_markdown(index = False)
    return f'### Datasets\n\n{table}'


def _format_auc(value: float, best: float) -> str:
    """Formats an AUC, in bold if it is the best.

    Args:
        value: the AUC, or NaN for a skipped run.
        best: the best AUC on the dataset.

    Returns:
        The formatted AUC.

    """
    if pd.isna(value):
        return '—'
    text = f'{value:.3f}'
    return f'**{text}**' if text == f'{best:.3f}' else text


def _head_to_head_table(auc: pd.DataFrame) -> str:
    """Compares the best `LogitEncoder` with the best other encoder.

    Args:
        auc: mean AUC by dataset, encoder, and classifier.

    Returns:
        A Markdown section with one row per dataset and classifier.

    """
    rows = []
    for (dataset, classifier), group in auc.groupby(
            ['dataset', 'classifier'], observed = True):
        ran = group.dropna(subset = ['value'])
        logit = ran[ran['family'] == 'logit_encode']
        other = ran[ran['family'] == 'category_encoders']
        if logit.empty or other.empty:
            continue
        best_logit = logit.loc[logit['value'].idxmax()]
        best_other = other.loc[other['value'].idxmax()]
        rows.append({
            'Dataset': dataset,
            'Classifier': _CLASSIFIER_NAMES[str(classifier)],
            'Best LogitEncoder': f'`{best_logit["encoder"]}`',
            'AUC': f'{best_logit["value"]:.3f}',
            'Best category_encoders': f'`{best_other["encoder"]}`',
            'AUC ': f'{best_other["value"]:.3f}',
            'Difference': f'{best_logit["value"] - best_other["value"]:+.3f}'})
    table = pd.DataFrame(rows)
    differences = table['Difference'].astype(float)
    wins = int((differences > 0).sum())
    ties = int((differences == 0).sum())
    counts = auc.drop_duplicates('encoder').groupby('family').size()
    summary = (
        f'The best `LogitEncoder` setting beats the best `category_encoders` '
        f'encoder in {wins} of {len(table)} dataset and classifier pairs '
        f'(and ties in {ties}), with a median difference of '
        f'{differences.median():+.3f} AUC. Picking the best of '
        f'{counts["logit_encode"]} settings after the fact flatters '
        f'`LogitEncoder`, just as picking the best of '
        f'{counts["category_encoders"]} encoders flatters '
        f'`category_encoders`.')
    return (
        f'### Best LogitEncoder against the best category_encoders encoder'
        f'\n\n{summary}\n\n{table.to_markdown(index = False)}')


def _like_for_like_table(auc: pd.DataFrame) -> str:
    """Ranks encoders separately on datasets with and without skipped runs.

    On the datasets where every encoder ran, every encoder is ranked. On the
    datasets where some encoders were skipped (those with thousands of
    categories) or failed, the encoders that ran on all of them are
    ranked. So every
    encoder in a table is ranked on the same datasets.

    Args:
        auc: mean AUC by dataset, encoder, and classifier.

    Returns:
        A Markdown section with the two rankings side by side.

    """
    wide = auc.pivot_table(
        index = ['dataset', 'classifier'],
        columns = 'encoder',
        values = 'value',
        aggfunc = 'first',
        dropna = False,
        observed = True)
    complete = wide.notna().all(axis = 1).groupby(
        level = 'dataset', observed = True).transform('all')
    sections = []
    for label, subset in (
            ('datasets where every encoder ran', wide[complete]),
            ('datasets with skipped or failed runs', wide[~complete])):
        rows = subset.dropna(axis = 1)
        if rows.empty:
            continue
        names = sorted(rows.index.get_level_values(0).unique().astype(str))
        table = pd.DataFrame({
            'Mean rank': rows.rank(axis = 1, ascending = False).mean(),
            'Mean AUC': rows.mean()}).sort_values('Mean rank')
        table['Mean rank'] = table['Mean rank'].map('{:.1f}'.format)
        table['Mean AUC'] = table['Mean AUC'].map('{:.3f}'.format)
        table.index = [f'`{name}`' for name in table.index]
        sections.append(
            f'**{len(names)} {label}** ({", ".join(names)}), with all '
            f'three classifiers:\n\n{table.to_markdown()}')
    tables = '\n\n'.join(sections)
    return (
        '### Like-for-like rankings\n\n'
        'These rankings compare each encoder only on datasets that every '
        'ranked encoder ran on.\n\n'
        f'{tables}')


def _logit_settings_table(ranks: pd.DataFrame) -> str:
    """Compares `LogitEncoder`'s encodings, models, and backends.

    Args:
        ranks: rank by dataset, encoder, and classifier.

    Returns:
        A Markdown section with the mean rank of each setting, by classifier.

    """
    logit = ranks[ranks['family'] == 'logit_encode'].copy()
    # Only the settings without extra columns are compared here.
    logit = logit[~logit['encoder'].str.endswith('.uncertainty')]
    parts = logit['encoder'].str.split('.', expand = True)
    logit['Encoding'] = parts[1]
    logit['Model'] = parts[2]
    logit['Backend'] = parts[3]
    sections = []
    for setting in ('Encoding', 'Model', 'Backend'):
        table = logit.pivot_table(
            index = setting,
            columns = 'classifier',
            values = 'rank',
            aggfunc = 'mean',
            observed = True)
        table = table[list(_CLASSIFIER_NAMES)].rename(
            columns = _CLASSIFIER_NAMES)
        table['All'] = logit.groupby(setting)['rank'].mean()
        sections.append(table.map('{:.1f}'.format).to_markdown())
    tables = '\n\n'.join(sections)
    return (
        '### LogitEncoder settings\n\n'
        'Mean rank (among all encoders) of the `LogitEncoder` runs with each '
        'encoding, model, and backend.\n\n'
        f'{tables}')


def _uncertainty_table(auc: pd.DataFrame) -> str:
    """Compares `LogitEncoder` with and without uncertainty columns.

    Args:
        auc: mean AUC by dataset, encoder, and classifier.

    Returns:
        A Markdown section with, for each setting that was also run with
        `return_uncertainty = True` and each classifier, how often the
        uncertainty columns raised the AUC and by how much on average.

    """
    wide = auc.pivot_table(
        index = ['dataset', 'classifier'],
        columns = 'encoder',
        values = 'value',
        aggfunc = 'first',
        observed = True)
    suffix = '.uncertainty'
    rows = []
    for name in wide.columns:
        if not name.endswith(suffix) or name[:-len(suffix)] not in wide:
            continue
        base = name[:-len(suffix)]
        differences = (wide[name] - wide[base]).dropna()
        for classifier, title in _CLASSIFIER_NAMES.items():
            by_classifier = differences.xs(
                classifier, level = 'classifier')
            rows.append({
                'Setting': f'`{base}`',
                'Classifier': title,
                'Higher AUC': (
                    f'{int((by_classifier > 0).sum())} of '
                    f'{len(by_classifier)}'),
                'Mean difference': f'{by_classifier.mean():+.4f}',
                'Largest gain': f'{by_classifier.max():+.4f}',
                'Largest loss': f'{by_classifier.min():+.4f}'})
    if not rows:
        return ''
    table = pd.DataFrame(rows).to_markdown(index = False)
    return (
        '### Uncertainty columns\n\n'
        'The AUC with `return_uncertainty = True` (which adds each '
        "value's standard error and each category's count) minus the AUC "
        'without, on each dataset.\n\n'
        f'{table}')


def _mean_scores(results: pd.DataFrame, score: str) -> pd.DataFrame:
    """Averages a score over the folds.

    Args:
        results: scores from `load_results`.
        score: column of the score to average.

    Returns:
        One row per dataset, encoder, and classifier, with the mean score in
        'value' (NaN for skipped or failed runs) and the encoder's family.

    """
    ok = results[results['status'] == 'ok']
    means = ok.groupby(
        ['dataset', 'encoder', 'classifier'],
        observed = True)[score].mean()
    keys = results[['dataset', 'encoder', 'classifier', 'family']]
    keys = keys.drop_duplicates()
    frame = keys.merge(
        means.rename('value').reset_index(),
        on = ['dataset', 'encoder', 'classifier'],
        how = 'left')
    frame['dataset'] = pd.Categorical(
        frame['dataset'],
        categories = results['dataset'].cat.categories,
        ordered = True)
    return frame


def _overall_table(
    results: pd.DataFrame,
    auc: pd.DataFrame,
    ranks: pd.DataFrame) -> str:
    """Makes the table that ranks every encoder.

    Args:
        results: scores from `load_results`.
        auc: mean AUC by dataset, encoder, and classifier.
        ranks: rank by dataset, encoder, and classifier.

    Returns:
        A Markdown section with one row per encoder, best mean rank first.

    """
    by_classifier = ranks.pivot_table(
        index = 'encoder',
        columns = 'classifier',
        values = 'rank',
        aggfunc = 'mean')
    table = pd.DataFrame({
        'Library': ranks.groupby('encoder')['family'].first().map(
            _FAMILY_NAMES),
        'Mean rank': ranks.groupby('encoder')['rank'].mean()})
    for classifier, title in _CLASSIFIER_NAMES.items():
        table[title] = by_classifier[classifier]
    table['Mean AUC'] = auc.groupby('encoder')['value'].mean()
    ok = results[results['status'] == 'ok']
    encode_seconds = ok.groupby(['encoder', 'dataset', 'fold'],
                                observed = True)['encode_seconds'].first()
    table['Median encode seconds'] = encode_seconds.groupby('encoder').median()
    table['Datasets run'] = ranks.groupby('encoder')['dataset'].nunique()
    table = table.sort_values('Mean rank')
    for column in ['Mean rank', *_CLASSIFIER_NAMES.values()]:
        table[column] = table[column].map('{:.1f}'.format)
    table['Mean AUC'] = table['Mean AUC'].map('{:.3f}'.format)
    table['Median encode seconds'] = table['Median encode seconds'].map(
        '{:.2f}'.format)
    table.index = [f'`{name}`' for name in table.index]
    n_datasets = results['dataset'].nunique()
    return (
        '### Overall ranking\n\n'
        f'Encoders are ranked by mean AUC on each of the {n_datasets} '
        f'datasets with each of the {len(_CLASSIFIER_NAMES)} classifiers '
        '(1 is best), and the ranks are averaged. An encoder skipped on a '
        'dataset is ranked only on the datasets it ran on, which flatters '
        'the one-column-per-category encoders, since they are skipped on '
        'the hardest (high-cardinality) datasets. "Mean AUC" has the same '
        'caveat.\n\n'
        f'{table.to_markdown()}')


def _ranks(auc: pd.DataFrame) -> pd.DataFrame:
    """Ranks the encoders on each dataset with each classifier.

    Args:
        auc: mean AUC by dataset, encoder, and classifier.

    Returns:
        The rows of `auc` that ran, with each encoder's 'rank' (1 is the
        highest AUC; ties share their average rank).

    """
    ranks = auc.dropna(subset = ['value']).copy()
    ranks['rank'] = ranks.groupby(
        ['dataset', 'classifier'],
        observed = True)['value'].rank(ascending = False, method = 'average')
    return ranks


def _skipped_table(results: pd.DataFrame) -> str:
    """Lists the skipped and failed runs.

    Args:
        results: scores from `load_results`.

    Returns:
        A Markdown section with one row per encoder and dataset that did not
        run, and why.

    """
    missing = results[results['status'] != 'ok']
    if missing.empty:
        return '### Skipped runs\n\nEvery encoder ran on every dataset.'
    missing = missing.drop_duplicates(['dataset', 'encoder'])
    rows = missing.assign(
        message = missing['message'].fillna('').str.slice(0, 120))
    table = rows[['dataset', 'encoder', 'status', 'message']].rename(
        columns = str.capitalize)
    table['Encoder'] = '`' + table['Encoder'] + '`'
    table = table.sort_values(['Dataset', 'Encoder'])
    return f'### Skipped runs\n\n{table.to_markdown(index = False)}'


if __name__ == '__main__':
    np.seterr(all = 'ignore')
    main()
