# logit-encode

| | |
| --- | --- |
| Version | [![PyPI Latest Release](https://img.shields.io/pypi/v/logit-encode.svg?style=for-the-badge&color=cornflowerblue&label=PyPI&logo=PyPI&logoColor=yellow)](https://pypi.org/project/logit-encode/) [![GitHub Latest Release](https://img.shields.io/github/v/tag/WithPrecedent/logit-encode?style=for-the-badge&color=forestgreen&label=GitHub&logo=github)](https://github.com/WithPrecedent/logit-encode/releases) |
| Status | [![Build Status](https://img.shields.io/github/actions/workflow/status/WithPrecedent/logit-encode/ci.yml?style=for-the-badge&branch=main&color=cadetblue&label=Tests&logo=pytest)](https://github.com/WithPrecedent/logit-encode/actions/workflows/ci.yml?query=branch%3Amain) [![Code Coverage](https://img.shields.io/codecov/c/github/WithPrecedent/logit-encode?style=for-the-badge&color=cadetblue&label=Coverage&logo=codecov)](https://app.codecov.io/gh/WithPrecedent/logit-encode) [![Development Status](https://img.shields.io/badge/Development-Active-seagreen?style=for-the-badge&logo=git)](https://www.repostatus.org/#active) [![Project Stability](https://img.shields.io/pypi/status/logit-encode?style=for-the-badge&logo=pypi&label=Stability&logoColor=yellow)](https://pypi.org/project/logit-encode/) |
| Documentation | [![Hosted By](https://img.shields.io/badge/Hosted_by-Github_Pages-blue?style=for-the-badge&color=forestgreen&logo=github)](https://WithPrecedent.github.io/logit-encode) |
| Tools | [![Documentation](https://img.shields.io/badge/MkDocs-magenta?style=for-the-badge&color=deepskyblue&logo=markdown&labelColor=gray)](https://squidfunk.github.io/mkdocs-material/) [![Linter](https://img.shields.io/endpoint?style=for-the-badge&url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![Type Checker](https://img.shields.io/badge/mypy-steelblue?style=for-the-badge&logo=python&logoColor=white&labelColor=gray)](https://mypy-lang.org/) [![Dependency Manager](https://img.shields.io/badge/uv-mediumpurple?style=for-the-badge&logo=uv&labelColor=gray)](https://docs.astral.sh/uv/) [![Pre-commit](https://img.shields.io/badge/pre--commit-darkolivegreen?style=for-the-badge&logo=pre-commit&logoColor=white&labelColor=gray)](https://pre-commit.com/) [![CI](https://img.shields.io/badge/GitHub_Actions-forestgreen?style=for-the-badge&logo=githubactions&labelColor=gray&logoColor=white)](https://github.com/features/actions) [![Editor Settings](https://img.shields.io/badge/Editor_Config-paleturquoise?style=for-the-badge&logo=editorconfig&labelColor=gray)](https://editorconfig.org/) [![Repository Template](https://img.shields.io/badge/snickerdoodle-bisque?style=for-the-badge&logo=cookiecutter&labelColor=gray)](https://www.github.com/WithPrecedent/snickerdoodle) [![Dependency Maintainer](https://img.shields.io/badge/dependabot-forestgreen?style=for-the-badge&logo=dependabot&logoColor=white&labelColor=gray)](https://github.com/dependabot) |
| Compatibility | [![Compatible Python Versions](https://img.shields.io/pypi/pyversions/logit-encode?style=for-the-badge&color=cornflowerblue&label=Python&logo=python&logoColor=yellow)](https://pypi.org/project/logit-encode/) [![Linux](https://img.shields.io/badge/Linux-lightseagreen?style=for-the-badge&logo=linux&labelColor=gray&logoColor=white)](https://www.linux.org/) [![MacOS](https://img.shields.io/badge/MacOS-antiquewhite?style=for-the-badge&logo=apple&labelColor=gray)](https://www.apple.com/macos/) [![Windows](https://img.shields.io/badge/Windows-blue?style=for-the-badge)](https://www.microsoft.com/en-us/windows?r=1) |
| Stats | [![PyPI Download Rate (per month)](https://img.shields.io/pypi/dm/logit-encode?style=for-the-badge&color=cornflowerblue&label=Downloads%20💾&logo=pypi&logoColor=yellow)](https://pypi.org/project/logit-encode/) [![GitHub Stars](https://img.shields.io/github/stars/WithPrecedent/logit-encode?style=for-the-badge&color=forestgreen&label=Stars%20⭐&logo=github)](https://github.com/WithPrecedent/logit-encode/stargazers) [![GitHub Contributors](https://img.shields.io/github/contributors/WithPrecedent/logit-encode?style=for-the-badge&color=forestgreen&label=Contributors%20🙋&logo=github)](https://github.com/WithPrecedent/logit-encode/graphs/contributors) [![GitHub Issues](https://img.shields.io/github/issues/WithPrecedent/logit-encode?style=for-the-badge&color=forestgreen&label=Issues%20📘&logo=github)](https://github.com/WithPrecedent/logit-encode/issues) [![GitHub Forks](https://img.shields.io/github/forks/WithPrecedent/logit-encode?style=for-the-badge&color=forestgreen&label=Forks%20🍴&logo=github)](https://github.com/WithPrecedent/logit-encode/forks) |
| | |

-----

## What is logit-encode?

`logit-encode` encodes categorical features with values from a logit
(logistic regression) model of a binary or multiclass outcome. Each
category is replaced by one of:

* its **log odds**: the average log odds of the outcome for rows in that
  category,
* its **coefficient**: the log odds ratio of the outcome for that category
  against a reference category, or
* its **marginal effect**: the average change in the probability of the
  outcome from moving a row from the reference category to that category.

The logit model can be fit with every column at once (`model = 'joint'`,
the default), so that each column's values are adjusted for the others, or
separately for each column (`model = 'univariate'`). Either
[scikit-learn](https://scikit-learn.org) or
[statsmodels](https://www.statsmodels.org) can fit it.

## Why use logit-encode?

* **A full scikit-learn transformer.** `LogitEncoder` works in pipelines,
  column transformers, cross-validation, and grid searches, supports
  `set_output` and `get_feature_names_out`, and passes scikit-learn's
  `check_estimator`.
* **A drop-in for `category_encoders`.** It takes the same parameters
  (including `min_group_size` and `composite_cols`), has the same attributes
  and methods, and handles inputs the same way as the encoders in
  [`category_encoders`](https://contrib.scikit-learn.org/category_encoders/),
  so it can replace `TargetEncoder` without other changes.
* **Readable and reversible.** `get_mapping` gives a table of each
  category's encoded values, and `inverse_transform` converts encoded data
  back to its categories.
* **No target leakage.** Like scikit-learn's `TargetEncoder`, it cross-fits
  the training rows, so each row is encoded by a model that never saw its
  outcome.
* **Shrinkage for rare categories.** The model's L2 (or L1) penalty pulls
  categories with few rows toward the reference category.
* **Interpretable values.** The encodings are quantities that analysts
  already report from logit models.
* **Multiclass outcomes.** An outcome with K classes gets K - 1 columns per
  categorical column, one for each class against the most frequent class.
* **Uncertainty columns.** `return_uncertainty = True` adds each value's
  standard error and each category's number of training rows, so a model
  can discount rare categories.
* **Interactions.** `interactions = [('state', 'county')]` encodes
  combinations of columns as columns of their own.
* **Fast.** The model is fit on the distinct combinations of categories
  and outcome, weighted by their counts, which gives the same estimates as
  fitting on every row.

### Comparison with [sklearn](https://github.com/scikit-learn/scikit-learn) and [category-encoders](https://github.com/scikit-learn-contrib/category_encoders)

<!-- comparison start -->

The plot and table compare the best `LogitEncoder` setting, the best `category_encoders` encoder, and scikit-learn's `TargetEncoder` on each of the nine benchmark datasets where every encoder ran: [tic-tac-toe](https://www.openml.org/d/50), [credit-approval](https://www.openml.org/d/29), [credit-g](https://www.openml.org/d/31), [dresses-sales](https://www.openml.org/d/23381), [colic](https://www.openml.org/d/25), [churn](https://www.openml.org/d/40701), [telco-churn](https://www.openml.org/d/42178), [adult](https://www.openml.org/d/1590), and [bank-marketing](https://www.openml.org/d/1461) (all from OpenML). Each dot is the area under the ROC curve (AUC) on held-out data, averaged over five cross-validation folds and three classifiers (logistic regression, gradient boosting, and random forest); higher is better. Every dataset is on the same scale, from 0.5 to 1, so encoders with similar AUCs overlap; the table below gives the exact values and names each dataset's best encoders.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/WithPrecedent/logit-encode/main/docs/img/comparison-dark.png">
  <img src="https://raw.githubusercontent.com/WithPrecedent/logit-encode/main/docs/img/comparison-light.png" alt="Dot plot of each library's best encoder's mean AUC on each of the nine datasets">
</picture>

| Dataset                                         | Best LogitEncoder setting          |   LogitEncoder AUC | Best category_encoders encoder   |   category_encoders AUC |   TargetEncoder AUC |
|:------------------------------------------------|:-----------------------------------|-------------------:|:---------------------------------|------------------------:|--------------------:|
| [tic-tac-toe](https://www.openml.org/d/50)      | log odds, joint                    |              0.998 | Hashing                          |                   0.998 |               0.928 |
| [credit-approval](https://www.openml.org/d/29)  | log odds, univariate + uncertainty |              0.931 | Gray                             |                   0.930 |               0.929 |
| [credit-g](https://www.openml.org/d/31)         | log odds, univariate               |              0.785 | CountTarget                      |                   0.791 |               0.784 |
| [dresses-sales](https://www.openml.org/d/23381) | log odds, univariate               |              0.633 | GLMM                             |                   0.636 |               0.614 |
| [colic](https://www.openml.org/d/25)            | log odds, univariate               |              0.904 | Summary                          |                   0.917 |               0.916 |
| [churn](https://www.openml.org/d/40701)         | marginal effects, joint            |              0.903 | CatBoost                         |                   0.900 |               0.902 |
| [telco-churn](https://www.openml.org/d/42178)   | log odds, joint                    |              0.840 | CatBoost                         |                   0.837 |               0.839 |
| [adult](https://www.openml.org/d/1590)          | log odds, joint                    |              0.915 | CatBoost                         |                   0.912 |               0.914 |
| [bank-marketing](https://www.openml.org/d/1461) | marginal effects, joint            |              0.919 | Helmert                          |                   0.921 |               0.918 |

The [benchmarks](https://WithPrecedent.github.io/logit-encode/benchmarks) compare every encoder, including on four datasets with thousands of categories per column, where `LogitEncoder` has the highest AUC by a wider margin.

<!-- comparison end -->

## Getting started

### Requirements

Python 3.11 or newer, with scikit-learn 1.8 or newer, statsmodels, and
`category_encoders`.

### Installation

To install `logit-encode`, use `pip`:

```sh
pip install logit-encode
```

### Usage

```python
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

from logit_encode import LogitEncoder

X = pd.DataFrame({
    'color': ['red', 'blue', 'red', 'green', 'blue', 'red'] * 50,
    'size': ['S', 'M', 'L', 'M', 'S', 'L'] * 50})
y = pd.Series([1, 0, 1, 0, 0, 1] * 50)

# Encode the training data (cross-fitted) and new data.
encoder = LogitEncoder(encoding = 'log_odds')
encoded = encoder.fit_transform(X, y)
new = encoder.transform(pd.DataFrame({'color': ['red'], 'size': ['XL']}))

# Or use it in a pipeline.
pipeline = make_pipeline(
    LogitEncoder(encoding = 'marginal_effect', return_uncertainty = True),
    LogisticRegression())
scores = cross_val_score(pipeline, X, y, scoring = 'roc_auc')
```

The [tutorial](https://WithPrecedent.github.io/logit-encode/tutorial)
explains each option.

## Contributing

Contributors are always welcome. Feel free to grab an [issue](https://www.github.com/WithPrecedent/logit-encode/issues) to work on or make a suggested improvement. If you wish to contribute, please read the [Contribution Guide](https://www.github.com/WithPrecedent/logit-encode/blob/main/CONTRIBUTING.md) and [Code of Conduct](https://www.github.com/WithPrecedent/logit-encode/blob/main/CODE_OF_CONDUCT.md).

## Similar Projects

* [`category_encoders`](https://contrib.scikit-learn.org/category_encoders/)
  has more than 20 encoders, including target, weight of evidence, and
  generalized linear mixed model (`GLMMEncoder`) encoders. `LogitEncoder`
  follows its interface.
* scikit-learn's
  [`TargetEncoder`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html)
  cross-fits shrunken category means, as `LogitEncoder` cross-fits logit
  models.

## Citation

If you use `logit-encode` in your work, please cite it. GitHub's "Cite this
repository" button uses the same information, from
[`CITATION.cff`](https://github.com/WithPrecedent/logit-encode/blob/main/CITATION.cff).

> Yung, Corey Rayburn. 2026. *logit-encode: Encoding Categorical Features
> with Logit Models* (version 0.1.1). Computer software.
> https://github.com/WithPrecedent/logit-encode.

```bibtex
@software{yung_logit_encode_2026,
  author = {Yung, Corey Rayburn},
  title = {{logit-encode}: Encoding Categorical Features with Logit Models},
  year = {2026},
  version = {0.1.1},
  license = {Apache-2.0},
  url = {https://github.com/WithPrecedent/logit-encode}
}
```

## Acknowledgments

The benchmarks use datasets from [OpenML](https://www.openml.org).

## License

Use of this repository is authorized under the [Apache Software License 2.0](https://www.github.com/WithPrecedent/logit-encode/blob/main/LICENSE).
