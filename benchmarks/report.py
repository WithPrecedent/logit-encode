"""Turns the benchmark scores into the documentation's tables.

The tables replace everything between `START_MARKER` and `END_MARKER` in
`DOCS_PAGE`, so the hand-written text around them is kept.

The tables measure each encoder by how far its AUC falls behind the best
encoder's AUC on the same dataset with the same classifier. Unlike ranks,
this keeps the size of the differences, which are often too small to matter.

    uv run --group benchmarks python -m benchmarks.report

Contents:
    DOCS_PAGE: the documentation page with the results.
    START_MARKER: marks the start of the generated tables.
    END_MARKER: marks the end of the generated tables.
    NEAR_BEST: largest AUC gap to the best encoder that counts as near best.
    load_results: reads every dataset's scores.
    display_name: turns an encoder's results name into a readable name.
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
NEAR_BEST: float = 0.005

_CLASSIFIER_NAMES: dict[str, str] = {
    'LogisticRegression': 'Logistic regression',
    'HistGradientBoosting': 'Gradient boosting',
    'RandomForest': 'Random forest'}
_ENCODING_NAMES: dict[str, str] = {
    'log_odds': 'log odds',
    'coefficient': 'coefficients',
    'marginal_effect': 'marginal effects'}
# Datasets with at most this many rows go in the "smaller datasets" tables.
_SMALL_ROWS: int = 7_500
# Cells that hold numbers (possibly bold, signed, with commas or a percent
# sign, or a dash for a skipped run), which are aligned right.
_NUMBER: str = r'\**[-+]?[\d,]*\.?\d+%?\**|—|\d+ of \d+'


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


def display_name(encoder: str) -> str:
    """Turns an encoder's results name into a readable name.

    Args:
        encoder: name in the results, such as 'Logit.log_odds.joint.sklearn'
            or 'ce.WOE'.

    Returns:
        A readable name, such as 'Logit log odds, joint' or 'WOE'.
        `category_encoders` encoders have no prefix, the statsmodels backend
        is named in parentheses, and uncertainty columns are '+ uncertainty'.

    """
    parts = encoder.split('.')
    if parts[0] == 'Logit':
        name = f'Logit {_ENCODING_NAMES[parts[1]]}, {parts[2]}'
        if parts[3] == 'statsmodels':
            name += ' (statsmodels)'
        if len(parts) > 4:  # noqa: PLR2004
            name += ' + uncertainty'
        return name
    if parts[0] == 'sklearn':
        return f'sklearn {parts[1]}'
    return parts[-1]


def build_report(results: pd.DataFrame) -> str:
    """Makes the Markdown tables from the scores.

    Args:
        results: scores from `load_results`.

    Returns:
        The Markdown text of the tables.

    """
    auc = _mean_scores(results)
    sections = [
        _reading_guide(),
        _datasets_table(results),
        *_summary_tables(results, auc),
        _logit_settings_tables(auc),
        _uncertainty_table(auc),
        _head_to_head_table(auc),
        _auc_tables(auc, results),
        _skipped_table(results)]
    return '\n\n'.join(section for section in sections if section)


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


def _auc_tables(auc: pd.DataFrame, results: pd.DataFrame) -> str:
    """Makes the collapsible tables of every encoder's AUC on each dataset.

    Args:
        auc: mean AUC and gap by dataset, encoder, and classifier.
        results: scores from `load_results`, for the datasets' sizes.

    Returns:
        A Markdown section with a collapsible block per classifier, each
        with a table for the smaller and the larger datasets.

    """
    sizes = results.drop_duplicates('dataset').set_index('dataset')['n_rows']
    groups = {
        'Smaller datasets': [
            name for name in auc['dataset'].cat.categories
            if sizes[name] <= _SMALL_ROWS],
        'Larger datasets': [
            name for name in auc['dataset'].cat.categories
            if sizes[name] > _SMALL_ROWS]}
    blocks = []
    for classifier, title in _CLASSIFIER_NAMES.items():
        tables = []
        for label, names in groups.items():
            subset = auc[
                (auc['classifier'] == classifier)
                & auc['dataset'].isin(names)]
            scores = subset.pivot_table(
                index = 'encoder',
                columns = 'dataset',
                values = 'value',
                aggfunc = 'first',
                dropna = False,
                observed = True)[names]
            order = subset.groupby('encoder')['gap'].mean().sort_values()
            scores = scores.reindex(order.index)
            best = scores.max()
            table = scores.apply(
                lambda column, top = best: column.map(
                    lambda value, peak = top[column.name]: _format_auc(
                        value, peak)))
            table.index = [display_name(name) for name in table.index]
            table.index.name = 'Encoder'
            tables.append(
                f'**{label}**\n\n'
                f'{_markdown(table)}')
        body = _indent('\n\n'.join(tables))
        blocks.append(f'??? info "AUC with {title.lower()}"\n\n{body}')
    blocks_text = '\n\n'.join(blocks)
    return (
        '### AUC on each dataset\n\n'
        'Mean AUC over the five folds. The best on each dataset is in bold, '
        'and "—" marks a skipped or failed run. Encoders are listed from '
        'smallest to largest average gap to the best. Click a classifier to '
        f'open its tables.\n\n{blocks_text}')


def _datasets_table(results: pd.DataFrame) -> str:
    """Makes the table that describes the datasets.

    Args:
        results: scores from `load_results`.

    Returns:
        A Markdown section with one row per dataset.

    """
    specs = {spec.name: spec for spec in datasets.DATASETS}
    first = results.drop_duplicates('dataset').sort_values(
        'dataset').set_index('dataset')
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
            'Most categories': f'{int(row["max_levels"]):,}'})
    table = _markdown(pd.DataFrame(rows), index = False)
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


def _gap_summary(
    frame: pd.DataFrame,
    by: str,
    seconds: pd.Series | None = None) -> pd.DataFrame:
    """Summarizes the gaps to the best encoder, by encoder or setting.

    Args:
        frame: rows of `_mean_scores` that ran.
        by: column to group by.
        seconds: median seconds to encode a fold, by `by`, or None.

    Returns:
        A table with the mean AUC, the average gap to the best (overall and
        by classifier), and the share of runs within `NEAR_BEST` of the
        best, sorted from smallest to largest average gap.

    """
    by_classifier = frame.pivot_table(
        index = by,
        columns = 'classifier',
        values = 'gap',
        aggfunc = 'mean',
        observed = True)
    groups = frame.groupby(by)
    table = pd.DataFrame({
        'Mean AUC': groups['value'].mean(),
        'Behind best': groups['gap'].mean()})
    for classifier, title in _CLASSIFIER_NAMES.items():
        table[title] = by_classifier[classifier]
    table['Near best'] = groups['gap'].apply(
        lambda gaps: (gaps <= NEAR_BEST + 1e-12).mean())
    if seconds is not None:
        table['Seconds'] = seconds
    table = table.sort_values('Behind best')
    table['Mean AUC'] = table['Mean AUC'].map('{:.3f}'.format)
    for column in ['Behind best', *_CLASSIFIER_NAMES.values()]:
        table[column] = table[column].map('{:.3f}'.format)
    table['Near best'] = table['Near best'].map('{:.0%}'.format)
    if seconds is not None:
        table['Seconds'] = table['Seconds'].map('{:.1f}'.format)
    return table


def _head_to_head_table(auc: pd.DataFrame) -> str:
    """Compares the best `LogitEncoder` with the best other encoder.

    Args:
        auc: mean AUC and gap by dataset, encoder, and classifier.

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
        difference = round(best_logit['value'], 3) - round(
            best_other['value'], 3)
        rows.append({
            'Dataset': dataset,
            'Classifier': _CLASSIFIER_NAMES[str(classifier)],
            'Best LogitEncoder': display_name(best_logit['encoder']),
            'AUC': f'{best_logit["value"]:.3f}',
            'Best category_encoders': display_name(best_other['encoder']),
            'AUC ': f'{best_other["value"]:.3f}',
            'Difference': (
                '0.000' if abs(difference) < 0.0005  # noqa: PLR2004
                else f'{difference:+.3f}')})
    table = pd.DataFrame(rows)
    differences = table['Difference'].astype(float)
    wins = int((differences > 0).sum())
    ties = int((differences == 0).sum())
    counts = auc.drop_duplicates('encoder').groupby('family').size()
    summary = (
        f'The best `LogitEncoder` setting beats the best `category_encoders` '
        f'encoder in {wins} of {len(table)} dataset and classifier pairs '
        f'(and ties in {ties}), with a median difference of '
        f'{abs(differences.median()):.3f} AUC. Picking the best of '
        f'{counts["logit_encode"]} settings after the fact flatters '
        f'`LogitEncoder`, just as picking the best of '
        f'{counts["category_encoders"]} encoders flatters '
        f'`category_encoders`.')
    body = _indent(_markdown(table, index = False))
    return (
        '### Best LogitEncoder against the best category_encoders encoder'
        f'\n\n{summary}\n\n'
        f'??? info "Each dataset and classifier"\n\n{body}')


def _indent(text: str) -> str:
    """Indents text by four spaces, to put it in a collapsible block.

    Args:
        text: Markdown text.

    Returns:
        The text with every non-empty line indented.

    """
    return '\n'.join(
        f'    {line}' if line else line for line in text.split('\n'))


def _left_out_note(encoders: set[str]) -> str:
    """Describes the encoders left out of a summary table.

    Args:
        encoders: results names of the encoders left out.

    Returns:
        A sentence naming them, with the statsmodels `LogitEncoder` settings
        grouped together, or '' if none were left out.

    """
    if not encoders:
        return ''
    statsmodels_settings = [
        name for name in encoders if name.endswith('.statsmodels')]
    names = sorted(
        display_name(name) for name in encoders
        if name not in statsmodels_settings)
    if statsmodels_settings:
        names.append('the statsmodels LogitEncoder settings')
    listed = names[0]
    if len(names) > 1:
        listed = f'{", ".join(names[:-1])}, and {names[-1]}'
    return (
        ' Encoders that did not run on all of them are left out: '
        f'{listed}.')


def _logit_settings_tables(auc: pd.DataFrame) -> str:
    """Compares `LogitEncoder`'s encodings, models, and backends.

    The encodings and models are compared with the sklearn backend, which
    ran on every dataset. The backends are compared on the datasets where
    the statsmodels backend ran.

    Args:
        auc: mean AUC and gap by dataset, encoder, and classifier.

    Returns:
        A Markdown section with the average gap to the best encoder of each
        setting, by classifier.

    """
    logit = auc[
        (auc['family'] == 'logit_encode')
        & ~auc['encoder'].str.endswith('.uncertainty')].dropna(
            subset = ['value']).copy()
    parts = logit['encoder'].str.split('.', expand = True)
    logit['Encoding'] = parts[1].map(_ENCODING_NAMES)
    logit['Model'] = parts[2]
    logit['Backend'] = parts[3]
    sklearn = logit[logit['Backend'] == 'sklearn']
    statsmodels_runs = logit[logit['Backend'] == 'statsmodels']
    shared = logit[logit['dataset'].isin(statsmodels_runs['dataset'])]
    sections = []
    for setting, frame in (
            ('Encoding', sklearn),
            ('Model', sklearn),
            ('Backend', shared)):
        table = _gap_summary(frame, setting).drop(columns = 'Mean AUC')
        sections.append(_markdown(table))
    tables = '\n\n'.join(sections)
    return (
        '### LogitEncoder settings\n\n'
        'The average gap to the best encoder (of any library) for the '
        '`LogitEncoder` settings with each encoding, model, and backend. '
        'Encodings and models are compared with the sklearn backend on all '
        'of the datasets; backends are compared on the datasets where '
        f'statsmodels ran.\n\n{tables}')


def _markdown(table: pd.DataFrame, index: bool = True) -> str:
    """Writes a table as Markdown, keeping its numbers as formatted.

    tabulate would otherwise parse formatted numbers and drop their trailing
    zeros (writing '0.010' as '0.01').

    Args:
        table: table whose cells are already formatted as text.
        index: whether to write the index as the first column.

    Returns:
        The Markdown table, with columns of numbers aligned right and the
        others aligned left.

    """
    columns = [table[column].astype(str) for column in table.columns]
    if index:
        columns.insert(0, pd.Series(table.index.astype(str)))
    align = [
        'right' if column.str.fullmatch(_NUMBER).all() else 'left'
        for column in columns]
    text: str = table.to_markdown(
        index = index,
        disable_numparse = True,
        colalign = align)
    return text


def _mean_scores(results: pd.DataFrame) -> pd.DataFrame:
    """Averages the AUC over the folds and finds the gap to the best.

    Args:
        results: scores from `load_results`.

    Returns:
        One row per dataset, encoder, and classifier, with the mean AUC in
        'value' (NaN for skipped or failed runs), its gap to the best mean
        AUC on that dataset with that classifier in 'gap', and the
        encoder's family.

    """
    ok = results[results['status'] == 'ok']
    means = ok.groupby(
        ['dataset', 'encoder', 'classifier'],
        observed = True)['auc'].mean()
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
    best = frame.groupby(
        ['dataset', 'classifier'],
        observed = True)['value'].transform('max')
    frame['gap'] = best - frame['value']
    return frame


def _reading_guide() -> str:
    """Explains the measures in the tables.

    Returns:
        A Markdown section that defines the tables' columns.

    """
    return (
        '### How to read the tables\n\n'
        "* **Behind best** is how far an encoder's AUC falls short of the "
        "best encoder's AUC on the same dataset with the same classifier, "
        'averaged over the datasets and classifiers. 0 means it was always '
        'the best; 0.010 means it was 0.01 AUC behind on average. The three '
        'columns after it break it down by classifier.\n'
        '* **Near best** is the share of datasets and classifiers on which '
        f'an encoder was within {NEAR_BEST} AUC of the best, a difference '
        'too small to matter in most uses.\n'
        '* **Seconds** is the median time to fit the encoder and encode one '
        'fold.\n'
        '* Names starting with "Logit" are `LogitEncoder` settings (with the '
        'sklearn backend unless "statsmodels" is named), "sklearn Target" '
        "is scikit-learn's `TargetEncoder`, and the other names are "
        '`category_encoders` encoders.')


def _skipped_table(results: pd.DataFrame) -> str:
    """Lists the skipped and failed runs, in a collapsible block.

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
        message = missing['message'].fillna('').str.slice(0, 120),
        encoder = missing['encoder'].map(display_name))
    table = rows[['dataset', 'encoder', 'status', 'message']].rename(
        columns = str.capitalize)
    table = table.sort_values(['Dataset', 'Encoder'])
    body = _indent(_markdown(table, index = False))
    return (
        '### Skipped runs\n\n'
        f'??? info "Encoders that were skipped or failed"\n\n{body}')


def _summary_tables(results: pd.DataFrame, auc: pd.DataFrame) -> list[str]:
    """Summarizes every encoder on datasets that every listed encoder ran.

    The datasets are split into those where every encoder ran and those
    where some were skipped or failed (the ones with thousands of
    categories). In each table, every encoder is measured on the same
    datasets, so the tables are fair comparisons.

    Args:
        results: scores from `load_results`.
        auc: mean AUC and gap by dataset, encoder, and classifier.

    Returns:
        A Markdown section for each group of datasets.

    """
    ok = results[results['status'] == 'ok']
    seconds_by_run = ok.groupby(
        ['dataset', 'encoder', 'fold'],
        observed = True)['encode_seconds'].first().reset_index()
    ran = auc.dropna(subset = ['value'])
    expected = auc.groupby('dataset', observed = True)['encoder'].nunique()
    complete = ran.groupby(['dataset', 'classifier'], observed = True)[
        'encoder'].nunique().groupby('dataset', observed = True).min()
    complete_names = [
        name for name in complete.index if complete[name] == expected[name]]
    sections = []
    for title, names in (
            ('Datasets where every encoder ran', complete_names),
            ('Datasets where some encoders were skipped or failed',
             [name for name in complete.index
              if name not in complete_names])):
        if not names:
            continue
        subset = ran[ran['dataset'].isin(names)]
        runs = subset.groupby('encoder').size()
        everywhere = runs[runs == runs.max()].index
        subset = subset[subset['encoder'].isin(everywhere)]
        seconds = seconds_by_run[
            seconds_by_run['dataset'].isin(names)
            & seconds_by_run['encoder'].isin(everywhere)].groupby(
                'encoder')['encode_seconds'].median()
        table = _gap_summary(subset, 'encoder', seconds)
        table.index = [display_name(name) for name in table.index]
        table.index.name = 'Encoder'
        note = _left_out_note(set(ran['encoder']) - set(everywhere))
        sections.append(
            f'### {title}\n\n'
            f'{len(names)} datasets ({", ".join(map(str, names))}), with '
            f'all three classifiers.{note}\n\n{_markdown(table)}')
    return sections


def _uncertainty_table(auc: pd.DataFrame) -> str:
    """Compares `LogitEncoder` with and without uncertainty columns.

    Args:
        auc: mean AUC and gap by dataset, encoder, and classifier.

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
                'Setting': display_name(base),
                'Classifier': title,
                'Higher AUC': (
                    f'{int((by_classifier > 0).sum())} of '
                    f'{len(by_classifier)}'),
                'Mean change': f'{by_classifier.mean():+.3f}',
                'Largest gain': f'{by_classifier.max():+.3f}',
                'Largest loss': f'{by_classifier.min():+.3f}'})
    if not rows:
        return ''
    table = _markdown(pd.DataFrame(rows), index = False)
    return (
        '### Uncertainty columns\n\n'
        'The change in AUC from `return_uncertainty = True` (which adds each '
        "value's standard error and each category's count), on each "
        f'dataset.\n\n{table}')


if __name__ == '__main__':
    np.seterr(all = 'ignore')
    main()
