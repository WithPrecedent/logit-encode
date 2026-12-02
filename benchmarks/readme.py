"""Writes the README's comparison with scikit-learn and category_encoders.

The comparison covers the datasets where every encoder ran, and shows, on
each dataset, the best `LogitEncoder` setting (with the sklearn backend), the
best `category_encoders` encoder, and scikit-learn's `TargetEncoder`. It
writes a table and a short description between `START_MARKER` and
`END_MARKER` in `README`, and a dot plot (in light and dark versions) to
`IMAGE_FOLDER`.

    uv run --group benchmarks python -m benchmarks.readme

Contents:
    README: the README file.
    START_MARKER: marks the start of the generated comparison.
    END_MARKER: marks the end of the generated comparison.
    IMAGE_FOLDER: where the plots are saved.
    Theme: colors for a light or dark plot.
    THEMES: the light and dark themes.
    comparison_section: makes the README's comparison text and table.
    best_by_library: finds each library's best encoder on each dataset.
    plot_comparison: draws each library's best encoder on each dataset.
    main: writes the README section and the plots.

"""

from __future__ import annotations

import dataclasses
import itertools
import pathlib

import matplotlib as mpl

mpl.use('Agg')

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

from benchmarks import datasets, report

ROOT: pathlib.Path = pathlib.Path(__file__).parent.parent
README: pathlib.Path = ROOT / 'README.md'
START_MARKER: str = '<!-- comparison start -->'
END_MARKER: str = '<!-- comparison end -->'
IMAGE_FOLDER: pathlib.Path = ROOT / 'docs' / 'img'

# Images are linked by absolute URL so they show on GitHub, PyPI, and the
# documentation site, which include the README from different folders.
_IMAGE_URL: str = (
    'https://raw.githubusercontent.com/WithPrecedent/logit-encode/main/'
    'docs/img')
_DOCS_URL: str = 'https://WithPrecedent.github.io/logit-encode/benchmarks'
# Small numbers are written as words in the README's prose.
_WORDS: dict[int, str] = dict(enumerate(
    ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight',
     'nine', 'ten']))
# The order of the libraries in the key.
_KEY_ORDER: tuple[str, ...] = (
    'logit_encode', 'category_encoders', 'sklearn')
_KEY_LABELS: dict[str, str] = {
    'logit_encode': 'Best LogitEncoder setting',
    'category_encoders': 'Best category_encoders encoder',
    'sklearn': 'scikit-learn TargetEncoder'}
# Opacity of the dots' fill, so that overlapping dots show through.
_DOT_ALPHA: float = 0.45
# Right edge (as a share of the width) of the plot, leaving room for
# each dataset's best encoders' names.
_PLOT_RIGHT: float = 0.76
# The AUC axis that every dataset band shares, and the step between ticks.
_SCALE: tuple[float, float] = (0.5, 1.0)
_TICK_STEP: float = 0.05
# Heights (in inches) of each dataset band and of the title and key.
_BAND_HEIGHT: float = 0.5
_HEADER_HEIGHT: float = 1.9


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
        divider: color of the lines between the dataset columns.
        library_colors: color of each library's dots.

    """

    name: str
    surface: str
    text: str
    secondary: str
    grid: str
    divider: str
    library_colors: dict[str, str]


THEMES: tuple[Theme, ...] = (
    Theme(
        name = 'light',
        surface = '#ffffff',
        text = '#191919',
        secondary = '#666666',
        grid = '#e7e7e7',
        divider = '#c2c2c2',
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
        divider = '#5a5a5a',
        library_colors = {
            'logit_encode': '#338ced',
            'category_encoders': '#e76624',
            'sklearn': '#00a888'}))


""" Public Functions """


def comparison_section(auc: pd.DataFrame, names: list[str]) -> str:
    """Makes the README's comparison text, plot, and table.

    Args:
        auc: mean AUC by dataset, encoder, and classifier, from
            `report.mean_scores`.
        names: datasets in the comparison.

    Returns:
        Markdown with a description, the plot (light or dark to match the
        reader's theme), and a table of each library's best encoder and its
        mean AUC on each dataset.

    """
    links = {
        spec.name: f'[{spec.name}](https://www.openml.org/d/{spec.data_id})'
        for spec in datasets.DATASETS}
    listed = ', '.join(links[name] for name in names[:-1])
    best = best_by_library(auc, names).set_index(['dataset', 'family'])
    rows = []
    for name in names:
        logit = best.loc[(name, 'logit_encode')]
        other = best.loc[(name, 'category_encoders')]
        target = best.loc[(name, 'sklearn')]
        rows.append({
            'Dataset': links[name],
            'Best LogitEncoder setting': report.display_name(
                logit['encoder']).removeprefix('Logit '),
            'LogitEncoder AUC': f'{logit["value"]:.3f}',
            'Best category_encoders encoder': report.display_name(
                other['encoder']),
            'category_encoders AUC': f'{other["value"]:.3f}',
            'TargetEncoder AUC': f'{target["value"]:.3f}'})
    table = pd.DataFrame(rows)
    picture = (
        '<picture>\n'
        '  <source media="(prefers-color-scheme: dark)" '
        f'srcset="{_IMAGE_URL}/comparison-dark.png">\n'
        f'  <img src="{_IMAGE_URL}/comparison-light.png" '
        'alt="Dot plot of each library\'s best encoder\'s mean AUC on each '
        'of the nine datasets">\n'
        '</picture>')
    return (
        'The plot and table compare the best `LogitEncoder` setting, the '
        "best `category_encoders` encoder, and scikit-learn's "
        '`TargetEncoder` on each of the '
        f'{_WORDS[len(names)]} benchmark datasets where every encoder '
        f'ran: {listed}, and {links[names[-1]]} (all from OpenML). Each '
        'dot is the area under the ROC curve (AUC) on held-out data, '
        'averaged over five cross-validation folds and three classifiers '
        '(logistic regression, gradient boosting, and random forest); '
        'higher is better. Every dataset is on the same scale, from 0.5 to '
        '1, so encoders with similar AUCs overlap; the table below gives '
        "the exact values and names each dataset's best encoders.\n\n"
        f'{picture}\n\n'
        f'{report.markdown_table(table, index = False)}\n\n'
        f'The [benchmarks]({_DOCS_URL}) compare every encoder, including on '
        'four datasets with thousands of categories per column, where '
        '`LogitEncoder` has the highest AUC by a wider margin.')


def best_by_library(auc: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Finds each library's best encoder on each dataset.

    The `LogitEncoder` settings are those with the sklearn backend, since
    the statsmodels backend gives the same values.

    Args:
        auc: mean AUC by dataset, encoder, and classifier, from
            `report.mean_scores`.
        names: datasets to compare on.

    Returns:
        One row per dataset and library, with the best encoder (by mean AUC
        over the classifiers) in 'encoder' and its mean AUC in 'value'.

    """
    subset = auc[
        auc['dataset'].isin(names)
        & ~auc['encoder'].str.contains('statsmodels')]
    means = subset.groupby(
        ['dataset', 'family', 'encoder'], observed = True)[
        'value'].mean().reset_index()
    best = means.loc[means.groupby(
        ['dataset', 'family'], observed = True)['value'].idxmax()]
    return best.reset_index(drop = True)


def plot_comparison(
    auc: pd.DataFrame,
    names: list[str],
    theme: Theme) -> plt.Figure:
    """Draws each library's best encoder on each dataset.

    Each dataset is a band across the width, named on the left, with one
    dot per library (its best encoder on that dataset) on one horizontal
    line at its AUC. Every band has the same AUC scale (`_SCALE`), labeled
    once at the bottom. The best `LogitEncoder` setting and
    `category_encoders` encoder are named on the right of each band. Lines
    separate the bands, and each library has one color.

    Args:
        auc: mean AUC by dataset, encoder, and classifier.
        names: datasets in the comparison, one band each.
        theme: colors for a light or dark plot.

    Returns:
        The figure.

    """
    best = best_by_library(auc, names).set_index(['dataset', 'family'])
    plt.rcParams['font.family'] = ['Segoe UI', 'Arial', 'DejaVu Sans']
    height = _BAND_HEIGHT * len(names) + _HEADER_HEIGHT
    figure = plt.figure(figsize = (10.0, height), facecolor = theme.surface)
    grid = figure.add_gridspec(
        len(names), 1,
        left = 0.17, right = _PLOT_RIGHT,
        top = 1 - (_HEADER_HEIGHT - 0.15) / height,
        bottom = 0.75 / height,
        hspace = 0.35)
    axes = [figure.add_subplot(grid[index, 0]) for index in range(len(names))]
    for index, (axis, name) in enumerate(zip(axes, names, strict = True)):
        axis.set_facecolor(theme.surface)
        axis.axhline(0.0, color = theme.grid, linewidth = 1.0, zorder = 1)
        for family in reversed(_KEY_ORDER):
            if (name, family) not in best.index:
                continue
            axis.plot(
                best.loc[(name, family), 'value'], 0.0,
                linestyle = 'none',
                marker = 'o',
                markersize = 13,
                # A see-through fill and a solid outline keep every dot
                # visible where dots overlap.
                markerfacecolor = to_rgba(
                    theme.library_colors[family], _DOT_ALPHA),
                markeredgecolor = theme.library_colors[family],
                markeredgewidth = 1.8,
                zorder = 3)
        _style_axis(axis, name, theme, bottom = index == len(names) - 1)
        position = axis.get_position()
        figure.text(
            _PLOT_RIGHT + 0.02, (position.y0 + position.y1) / 2,
            _winners_label(best, name),
            color = theme.secondary, fontsize = 9.5, va = 'center',
            linespacing = 1.3)
    _add_dividers(figure, axes, theme)
    top = 1 - 0.18 / height
    figure.text(
        0.012, top,
        "Each library's best encoder on the nine datasets",
        color = theme.text, fontsize = 16, fontweight = 'bold', va = 'top')
    figure.text(
        0.012, top - 0.36 / height,
        'Mean AUC over five folds and three classifiers. Further right is '
        'better.',
        color = theme.secondary, fontsize = 11.5, va = 'top')
    _add_key(figure, theme, top - 0.95 / height)
    first = axes[0].get_position()
    figure.text(
        _PLOT_RIGHT + 0.02, first.y1 + 0.2 / height, 'Best encoders',
        color = theme.text, fontsize = 10, fontweight = 'bold',
        va = 'bottom')
    return figure


def main() -> None:
    """Writes the README section and the light and dark plots."""
    auc = report.mean_scores(report.load_results())
    names = report.complete_datasets(auc)
    section = comparison_section(auc, names)
    text = README.read_text(encoding = 'utf-8')
    before, rest = text.split(START_MARKER)
    _, after = rest.split(END_MARKER)
    README.write_text(
        f'{before}{START_MARKER}\n\n{section}\n\n{END_MARKER}{after}',
        encoding = 'utf-8')
    IMAGE_FOLDER.mkdir(parents = True, exist_ok = True)
    for theme in THEMES:
        figure = plot_comparison(auc, names, theme)
        path = IMAGE_FOLDER / f'comparison-{theme.name}.png'
        figure.savefig(path, dpi = 160, facecolor = theme.surface)
        plt.close(figure)
    print(f'Wrote {README} and the plots in {IMAGE_FOLDER}')  # noqa: T201


""" Private Functions """


def _add_dividers(
    figure: plt.Figure,
    axes: list[plt.Axes],
    theme: Theme) -> None:
    """Draws a horizontal line between each pair of dataset bands.

    Args:
        figure: the figure.
        axes: the bands' axes, top to bottom.
        theme: colors for a light or dark plot.

    """
    renderer = figure.canvas.get_renderer()
    for upper, lower in itertools.pairwise(axes):
        # Halfway between one band's tick labels and the next band's top.
        bottom = upper.get_tightbbox(renderer)
        start = (
            bottom.y0 / figure.bbox.height if bottom is not None
            else upper.get_position().y0)
        y = (start + lower.get_position().y1) / 2
        figure.add_artist(Line2D(
            [0.012, 0.975], [y, y],
            transform = figure.transFigure,
            color = theme.divider,
            linewidth = 1.0))


def _add_key(figure: plt.Figure, theme: Theme, y: float) -> None:
    """Adds a one-row key to the libraries' colors below the title.

    Args:
        figure: the figure.
        theme: colors for a light or dark plot.
        y: height (as a share of the figure) of the key.

    """
    handles = [
        Line2D(
            [], [],
            linestyle = 'none',
            marker = 'o',
            markersize = 12,
            markerfacecolor = to_rgba(
                theme.library_colors[family], _DOT_ALPHA),
            markeredgecolor = theme.library_colors[family],
            markeredgewidth = 1.8)
        for family in _KEY_ORDER]
    figure.legend(
        handles, [_KEY_LABELS[family] for family in _KEY_ORDER],
        loc = 'center left',
        bbox_to_anchor = (0.005, y),
        ncol = len(_KEY_ORDER),
        frameon = False,
        fontsize = 11.5,
        handletextpad = 0.25,
        columnspacing = 1.6,
        borderaxespad = 0.0,
        labelcolor = theme.text)


def _winners_label(best: pd.DataFrame, name: str) -> str:
    """Names a dataset's best `LogitEncoder` and `category_encoders` encoder.

    Args:
        best: each library's best encoder, indexed by dataset and library.
        name: the dataset.

    Returns:
        Two lines: the best `LogitEncoder` setting and the best
        `category_encoders` encoder.

    """
    logit = report.display_name(
        best.loc[(name, 'logit_encode'), 'encoder']).removeprefix('Logit ')
    logit = logit.replace(' + uncertainty', ' + SE')
    other = report.display_name(
        best.loc[(name, 'category_encoders'), 'encoder'])
    return f'Logit: {logit}\nce: {other}'


def _key_label(encoder: str) -> str:
    """Returns an encoder's name in the key, without its library's prefix.

    Args:
        encoder: results name of the encoder.

    Returns:
        The name, such as 'coefficients' for a joint `LogitEncoder` setting
        or 'TargetEncoder' for scikit-learn's.

    """
    if encoder == 'sklearn.Target':
        return 'TargetEncoder'
    name = report.display_name(encoder).removeprefix('Logit ')
    return name.removesuffix(', joint')


def _style_axis(
    axis: plt.Axes,
    name: str,
    theme: Theme,
    bottom: bool) -> None:
    """Styles one dataset's band, with its name on the left.

    Every band has the same AUC scale (`_SCALE`) and gridlines, but only the
    bottom band shows the axis's labels.

    Args:
        axis: the band.
        name: the dataset's name.
        theme: colors for a light or dark plot.
        bottom: whether the band is the bottom one, which shows the axis.

    """
    axis.set_ylim(-1.0, 1.0)
    axis.set_yticks([])
    axis.set_ylabel(
        name, color = theme.text, fontsize = 12, fontweight = 'bold',
        rotation = 0, ha = 'right', va = 'center', labelpad = 14)
    axis.set_xlim(*_SCALE)
    axis.xaxis.set_major_locator(MultipleLocator(_TICK_STEP))
    axis.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    axis.tick_params(
        axis = 'x', colors = theme.secondary, labelsize = 10.5,
        length = 3 if bottom else 0, color = theme.grid, pad = 3,
        labelbottom = bottom)
    if bottom:
        axis.set_xlabel(
            'AUC', color = theme.secondary, fontsize = 11, labelpad = 6)
    axis.grid(axis = 'x', color = theme.grid, linewidth = 0.8, zorder = 0)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)


if __name__ == '__main__':
    main()
