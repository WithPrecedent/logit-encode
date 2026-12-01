"""Writes the README's comparison with scikit-learn and category_encoders.

The comparison covers the datasets where every encoder ran, and shows
scikit-learn's `TargetEncoder`, the `category_encoders` encoders with the
highest mean AUC, and the `LogitEncoder` settings (with the sklearn backend)
with the highest mean AUC. It writes a table and a short description between
`START_MARKER` and `END_MARKER` in `README`, and a dot plot (in light and
dark versions) to `IMAGE_FOLDER`.

    uv run --group benchmarks python -m benchmarks.readme

Contents:
    README: the README file.
    START_MARKER: marks the start of the generated comparison.
    END_MARKER: marks the end of the generated comparison.
    IMAGE_FOLDER: where the plots are saved.
    N_CATEGORY_ENCODERS: number of `category_encoders` encoders shown.
    N_LOGIT_SETTINGS: number of `LogitEncoder` settings shown.
    Theme: colors for a light or dark plot.
    THEMES: the light and dark themes.
    comparison_encoders: picks the encoders to compare.
    comparison_section: makes the README's comparison text and table.
    plot_comparison: draws the comparison as a grid of dot plots, one per
        dataset.
    main: writes the README section and the plots.

"""

from __future__ import annotations

import dataclasses
import pathlib

import matplotlib as mpl

mpl.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from benchmarks import datasets, report

ROOT: pathlib.Path = pathlib.Path(__file__).parent.parent
README: pathlib.Path = ROOT / 'README.md'
START_MARKER: str = '<!-- comparison start -->'
END_MARKER: str = '<!-- comparison end -->'
IMAGE_FOLDER: pathlib.Path = ROOT / 'docs' / 'img'
N_CATEGORY_ENCODERS: int = 5
N_LOGIT_SETTINGS: int = 3

# Images are linked by absolute URL so they show on GitHub, PyPI, and the
# documentation site, which include the README from different folders.
_IMAGE_URL: str = (
    'https://raw.githubusercontent.com/WithPrecedent/logit-encode/main/'
    'docs/img')
_DOCS_URL: str = 'https://WithPrecedent.github.io/logit-encode/benchmarks'
_FAMILIES: dict[str, str] = {
    'sklearn': 'scikit-learn',
    'category_encoders': 'category_encoders',
    'logit_encode': 'logit-encode'}
# Small numbers are written as words in the README's prose.
_WORDS: dict[int, str] = dict(enumerate(
    ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight',
     'nine', 'ten']))
# Panels per row of the plot.
_GRID_COLUMNS: int = 3


@dataclasses.dataclass(frozen = True)
class Theme:
    """Colors for a light or dark plot.

    The library colors are the first three slots of the reference
    categorical palette, which stay distinguishable (including for color
    vision deficiencies) in any pairing, as a dot plot needs.

    Args:
        name: 'light' or 'dark', used in the image's file name.
        surface: background color.
        text: color of titles and values.
        secondary: color of axis labels, ticks, and the legend.
        grid: color of the gridlines.
        library_colors: color of each library's dots.

    """

    name: str
    surface: str
    text: str
    secondary: str
    grid: str
    library_colors: dict[str, str]


THEMES: tuple[Theme, ...] = (
    Theme(
        name = 'light',
        surface = '#ffffff',
        text = '#191919',
        secondary = '#666666',
        grid = '#e7e7e7',
        library_colors = {
            'logit_encode': '#257de0',
            'category_encoders': '#f47230',
            'sklearn': '#00b894'}),
    Theme(
        name = 'dark',
        surface = '#191919',
        text = '#efefef',
        secondary = '#9c9c9c',
        grid = '#303030',
        library_colors = {
            'logit_encode': '#338ced',
            'category_encoders': '#e76624',
            'sklearn': '#00a888'}))


""" Public Functions """


def comparison_encoders(auc: pd.DataFrame, names: list[str]) -> list[str]:
    """Picks the encoders to compare.

    Args:
        auc: mean AUC by dataset, encoder, and classifier, from
            `report.mean_scores`.
        names: datasets to rank the encoders on.

    Returns:
        scikit-learn's `TargetEncoder`, then the `N_CATEGORY_ENCODERS`
        `category_encoders` encoders, then the `N_LOGIT_SETTINGS`
        `LogitEncoder` settings with the sklearn backend, each group in
        order of mean AUC on `names` (over every classifier).

    """
    means = (
        auc[auc['dataset'].isin(names)]
        .groupby(['family', 'encoder'])['value'].mean()
        .sort_values(ascending = False)
        .reset_index())
    category_encoders = means[means['family'] == 'category_encoders']
    logit = means[
        (means['family'] == 'logit_encode')
        & ~means['encoder'].str.contains('statsmodels')]
    return [
        'sklearn.Target',
        *category_encoders['encoder'].head(N_CATEGORY_ENCODERS),
        *logit['encoder'].head(N_LOGIT_SETTINGS)]


def comparison_section(
    auc: pd.DataFrame,
    names: list[str],
    encoders: list[str]) -> str:
    """Makes the README's comparison text, plot, and table.

    Args:
        auc: mean AUC by dataset, encoder, and classifier.
        names: datasets in the comparison.
        encoders: encoders in the comparison.

    Returns:
        Markdown with a description, the plot (light or dark to match the
        reader's theme), and a table of each encoder's mean AUC.

    """
    links = {
        spec.name: f'[{spec.name}](https://www.openml.org/d/{spec.data_id})'
        for spec in datasets.DATASETS}
    listed = ', '.join(links[name] for name in names[:-1])
    subset = auc[auc['dataset'].isin(names) & auc['encoder'].isin(encoders)]
    table = report.auc_summary(subset, 'encoder')
    families = subset.groupby('encoder')['family'].first()
    table.insert(0, 'Library', [
        _FAMILIES[families[name]] for name in table.index])
    table.index = [report.display_name(name) for name in table.index]
    table.index.name = 'Encoder'
    picture = (
        '<picture>\n'
        '  <source media="(prefers-color-scheme: dark)" '
        f'srcset="{_IMAGE_URL}/comparison-dark.png">\n'
        f'  <img src="{_IMAGE_URL}/comparison-light.png" '
        'alt="Dot plot of each encoder\'s mean AUC on each of the nine '
        'datasets">\n'
        '</picture>')
    return (
        "The plot and table compare scikit-learn's `TargetEncoder`, the "
        f'{_WORDS[N_CATEGORY_ENCODERS]} `category_encoders` encoders, and '
        f'the {_WORDS[N_LOGIT_SETTINGS]} `LogitEncoder` settings with the '
        f'highest mean AUC on the {_WORDS[len(names)]} benchmark datasets '
        'where every encoder '
        f'ran: {listed}, and {links[names[-1]]} (all from OpenML). Each '
        'dot is the area under the ROC curve (AUC) on held-out data, '
        'averaged over five cross-validation folds and three classifiers '
        '(logistic regression, gradient boosting, and random forest); '
        'higher is better. Each dataset has its own scale, since some are '
        'much harder to predict than others. The `LogitEncoder` settings '
        "shown all use the joint model (the default).\n\n"
        f'{picture}\n\n'
        f'{report.markdown_table(table)}\n\n'
        f'The [benchmarks]({_DOCS_URL}) compare every encoder, including on '
        'four datasets with thousands of categories per column, where '
        '`LogitEncoder` has the highest AUC by a wider margin.')


def plot_comparison(
    auc: pd.DataFrame,
    names: list[str],
    encoders: list[str],
    theme: Theme) -> plt.Figure:
    """Draws the comparison as a grid of dot plots, one per dataset.

    Each panel has one row per encoder, named on the left of each row of
    panels and in the same order (highest mean AUC first) in every panel,
    and its own AUC scale. Each library has one color.

    Args:
        auc: mean AUC by dataset, encoder, and classifier.
        names: datasets in the comparison, one panel each.
        encoders: encoders in the comparison, from `comparison_encoders`.
        theme: colors for a light or dark plot.

    Returns:
        The figure.

    """
    subset = auc[auc['dataset'].isin(names) & auc['encoder'].isin(encoders)]
    means = subset.groupby(['dataset', 'encoder'], observed = True)[
        'value'].mean()
    families = subset.groupby('encoder')['family'].first()
    order = list(
        subset.groupby('encoder')['value'].mean().sort_values(
            ascending = False).index)
    labels = _row_labels(order)
    rows = np.arange(len(order))[::-1]
    plt.rcParams['font.family'] = ['Segoe UI', 'Arial', 'DejaVu Sans']
    n_rows = int(np.ceil(len(names) / _GRID_COLUMNS))
    figure, axes = plt.subplots(
        n_rows, _GRID_COLUMNS,
        figsize = (10.0, 2.75 * n_rows + 1.3),
        sharey = True,
        facecolor = theme.surface,
        squeeze = False)
    colors = [theme.library_colors[families[name]] for name in order]
    for index, axis in enumerate(axes.flat):
        if index >= len(names):
            axis.set_visible(False)
            continue
        name = names[index]
        values = [means[(name, encoder)] for encoder in order]
        axis.set_facecolor(theme.surface)
        for row in rows:
            axis.axhline(row, color = theme.grid, linewidth = 0.8, zorder = 0)
        axis.scatter(
            values, rows,
            s = 70,
            c = colors,
            edgecolors = theme.surface,
            linewidths = 1.5,
            zorder = 3)
        _style_axis(axis, name, theme)
        axis.set_yticks(rows, labels)
        axis.set_ylim(-0.6, len(order) - 0.4)
    figure.text(
        0.012, 0.99,
        'Mean AUC on the nine datasets where every encoder ran',
        color = theme.text, fontsize = 16, fontweight = 'bold', va = 'top')
    figure.text(
        0.012, 0.955,
        'Averaged over five folds and three classifiers. Higher (further '
        'right) is better; each dataset has its own scale.',
        color = theme.secondary, fontsize = 11.5, va = 'top')
    _add_library_key(figure, families, theme)
    figure.subplots_adjust(
        left = 0.2, right = 0.975, top = 0.865, bottom = 0.04,
        wspace = 0.12, hspace = 0.42)
    return figure


def main() -> None:
    """Writes the README section and the light and dark plots."""
    auc = report.mean_scores(report.load_results())
    names = report.complete_datasets(auc)
    encoders = comparison_encoders(auc, names)
    section = comparison_section(auc, names, encoders)
    text = README.read_text(encoding = 'utf-8')
    before, rest = text.split(START_MARKER)
    _, after = rest.split(END_MARKER)
    README.write_text(
        f'{before}{START_MARKER}\n\n{section}\n\n{END_MARKER}{after}',
        encoding = 'utf-8')
    IMAGE_FOLDER.mkdir(parents = True, exist_ok = True)
    for theme in THEMES:
        figure = plot_comparison(auc, names, encoders, theme)
        path = IMAGE_FOLDER / f'comparison-{theme.name}.png'
        figure.savefig(path, dpi = 160, facecolor = theme.surface)
        plt.close(figure)
    print(f'Wrote {README} and the plots in {IMAGE_FOLDER}')  # noqa: T201


""" Private Functions """


def _add_library_key(
    figure: plt.Figure,
    families: pd.Series,
    theme: Theme) -> None:
    """Adds a key to the libraries' colors below the title.

    Args:
        figure: the figure.
        families: library of each encoder.
        theme: colors for a light or dark plot.

    """
    present = [family for family in _FAMILIES if family in set(families)]
    handles = [
        Line2D(
            [], [],
            linestyle = 'none',
            marker = 'o',
            markersize = 9,
            markerfacecolor = theme.library_colors[family],
            markeredgecolor = theme.surface)
        for family in present]
    figure.legend(
        handles, [_FAMILIES[family] for family in present],
        loc = 'upper left',
        bbox_to_anchor = (0.004, 0.93),
        ncol = len(present),
        frameon = False,
        fontsize = 11.5,
        handletextpad = 0.2,
        columnspacing = 1.4,
        labelcolor = theme.text)


def _row_labels(encoders: list[str]) -> list[str]:
    """Returns short row labels for the encoders.

    `LogitEncoder` settings that share a model drop its name (the README
    section says which model they use), and scikit-learn's encoder is named
    as in its library.

    Args:
        encoders: results names of the encoders.

    Returns:
        A label for each encoder.

    """
    names = [report.display_name(encoder) for encoder in encoders]
    logit = [name for name in names if name.startswith('Logit ')]
    models = {name.split(', ')[-1] for name in logit if ', ' in name}
    labels = []
    for encoder, name in zip(encoders, names, strict = True):
        if encoder == 'sklearn.Target':
            labels.append('sklearn TargetEncoder')
        elif name.startswith('Logit ') and len(models) == 1:
            labels.append(name.rsplit(', ', 1)[0])
        else:
            labels.append(name)
    return labels


def _style_axis(axis: plt.Axes, name: str, theme: Theme) -> None:
    """Styles one dataset's panel.

    Args:
        axis: the panel.
        name: the dataset's name, used as the panel's title.
        theme: colors for a light or dark plot.

    """
    axis.set_title(
        name, color = theme.text, fontsize = 12.5, fontweight = 'bold',
        loc = 'left', pad = 6)
    low, high = axis.get_xlim()
    padding = (high - low) * 0.08
    axis.set_xlim(low - padding, high + padding)
    # Steps of 1, 2, or 5 in the last place (never 2.5), so three decimals
    # show every tick exactly.
    axis.xaxis.set_major_locator(MaxNLocator(nbins = 3, steps = [1, 2, 5, 10]))
    axis.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    axis.tick_params(
        axis = 'x', colors = theme.secondary, labelsize = 10.5, length = 0,
        pad = 4)
    axis.tick_params(
        axis = 'y', colors = theme.text, labelsize = 11, length = 0, pad = 6)
    for spine in axis.spines.values():
        spine.set_visible(False)


if __name__ == '__main__':
    main()
