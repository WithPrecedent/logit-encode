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
    plot_comparison: draws the comparison as one panel per dataset.
    main: writes the README section and the plots.

"""

from __future__ import annotations

import dataclasses
import pathlib

import matplotlib as mpl

mpl.use('Agg')

import matplotlib.pyplot as plt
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
# Each library's marker shapes, in order of mean AUC within the library.
_MARKERS: tuple[str, ...] = ('o', 's', 'D', '^', 'v')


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
        'much harder to predict than others.\n\n'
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
    """Draws the comparison as one panel per dataset.

    Each panel shows one dot per encoder at the same horizontal position in
    every panel, grouped by library. Each library has one color, and each
    encoder within it a marker shape.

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
    styles = _styles(encoders, families, theme)
    plt.rcParams['font.family'] = ['Segoe UI', 'Arial', 'DejaVu Sans']
    figure, axes = plt.subplots(
        1, len(names),
        figsize = (1.5 * len(names), 5.4),
        facecolor = theme.surface)
    for axis, name in zip(axes, names, strict = True):
        axis.set_facecolor(theme.surface)
        for encoder in encoders:
            style = styles[encoder]
            axis.plot(
                style['x'], means[(name, encoder)],
                linestyle = 'none',
                marker = style['marker'],
                markersize = 10,
                markerfacecolor = style['color'],
                markeredgecolor = theme.surface,
                markeredgewidth = 1.5,
                zorder = 3)
        _style_axis(axis, name, theme)
        positions = [float(style['x']) for style in styles.values()]
        axis.set_xlim(min(positions) - 0.7, max(positions) + 0.7)
    figure.text(
        0.01, 0.975,
        'Mean AUC on the nine datasets where every encoder ran',
        color = theme.text, fontsize = 17, fontweight = 'bold',
        va = 'top')
    figure.text(
        0.01, 0.905,
        'Averaged over five folds and three classifiers. Higher is better; '
        'each dataset has its own scale.',
        color = theme.secondary, fontsize = 13, va = 'top')
    _add_legends(figure, encoders, families, styles, theme)
    figure.subplots_adjust(
        left = 0.04, right = 0.985, top = 0.6, bottom = 0.04,
        wspace = 0.55)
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
        figure.savefig(path, dpi = 200, facecolor = theme.surface)
        plt.close(figure)
    print(f'Wrote {README} and the plots in {IMAGE_FOLDER}')  # noqa: T201


""" Private Functions """


def _add_legends(
    figure: plt.Figure,
    encoders: list[str],
    families: pd.Series,
    styles: dict[str, dict[str, object]],
    theme: Theme) -> None:
    """Adds one legend per library, side by side below the title.

    Args:
        figure: the figure.
        encoders: encoders in the comparison.
        families: library of each encoder.
        styles: position, marker, and color of each encoder.
        theme: colors for a light or dark plot.

    """
    left = 0.008
    renderer = figure.canvas.get_renderer()
    for family, library in _FAMILIES.items():
        members = [name for name in encoders if families[name] == family]
        handles = [
            Line2D(
                [], [],
                linestyle = 'none',
                marker = styles[name]['marker'],
                markersize = 10,
                markerfacecolor = styles[name]['color'],
                markeredgecolor = theme.surface,
                markeredgewidth = 1.5)
            for name in members]
        labels = [_legend_label(name) for name in members]
        title = library
        # Settings that share a model name it once, in the legend's title.
        models = {label.split(', ')[-1] for label in labels if ', ' in label}
        if len(models) == 1 and all(', ' in label for label in labels):
            model = models.pop()
            labels = [label.removesuffix(f', {model}') for label in labels]
            title = f'{title} ({model} model)'
        legend = figure.legend(
            handles, labels,
            title = title,
            loc = 'upper left',
            bbox_to_anchor = (left, 0.83),
            ncol = len(members),
            frameon = False,
            fontsize = 12.5,
            title_fontsize = 12.5,
            handletextpad = 0.3,
            columnspacing = 0.8,
            alignment = 'left',
            labelcolor = theme.secondary)
        legend.get_title().set_color(theme.text)
        legend.get_title().set_fontweight('bold')
        width = legend.get_window_extent(renderer).width
        left += width / figure.bbox.width + 0.015


def _legend_label(encoder: str) -> str:
    """Returns an encoder's label within its library's legend.

    Args:
        encoder: name in the results.

    Returns:
        The name without its library's prefix, such as 'coefficients,
        joint' for a `LogitEncoder` setting or 'TargetEncoder' for
        scikit-learn's.

    """
    if encoder == 'sklearn.Target':
        return 'TargetEncoder'
    name = report.display_name(encoder)
    return name.removeprefix('Logit ')


def _style_axis(axis: plt.Axes, name: str, theme: Theme) -> None:
    """Styles one dataset's panel.

    Args:
        axis: the panel.
        name: the dataset's name, used as the panel's title.
        theme: colors for a light or dark plot.

    """
    axis.set_title(name, color = theme.text, fontsize = 13, pad = 10)
    axis.set_xticks([])
    low, high = axis.get_ylim()
    padding = (high - low) * 0.15
    axis.set_ylim(low - padding, high + padding)
    # Three decimals on every tick, so no tick is shown rounded.
    axis.yaxis.set_major_locator(MaxNLocator(nbins = 3))
    axis.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    axis.tick_params(
        axis = 'y', colors = theme.secondary, labelsize = 11, length = 0,
        pad = 3)
    axis.grid(axis = 'y', color = theme.grid, linewidth = 0.8, zorder = 0)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)


def _styles(
    encoders: list[str],
    families: pd.Series,
    theme: Theme) -> dict[str, dict[str, object]]:
    """Returns each encoder's position, marker, and color.

    Encoders are placed left to right in the order given, with a wider gap
    between libraries. Each library has one color, and each encoder within
    it its own marker shape.

    Args:
        encoders: encoders in the comparison, grouped by library.
        families: library of each encoder.
        theme: colors for a light or dark plot.

    Returns:
        For each encoder, its 'x' position, 'marker', and 'color'.

    """
    styles: dict[str, dict[str, object]] = {}
    x = 0.0
    previous = None
    counts: dict[str, int] = {}
    for encoder in encoders:
        family = families[encoder]
        if previous is not None and family != previous:
            x += 0.8
        index = counts.get(family, 0)
        counts[family] = index + 1
        styles[encoder] = {
            'x': x,
            'marker': _MARKERS[index],
            'color': theme.library_colors[family]}
        previous = family
        x += 1.0
    return styles


if __name__ == '__main__':
    main()
