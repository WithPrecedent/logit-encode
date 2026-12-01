# Benchmarks

These benchmarks compare `LogitEncoder` with every encoder in
[`category_encoders`](https://contrib.scikit-learn.org/category_encoders/)
(and with scikit-learn's `TargetEncoder`) on public binary classification
datasets from [OpenML](https://www.openml.org). They test every combination
of `LogitEncoder`'s three encodings (log odds, coefficients, and marginal
effects), two models (univariate and joint), and two backends (sklearn and
statsmodels), plus its uncertainty columns.

## Findings

<!-- findings start -->
* **On datasets with thousands of categories per column, `LogitEncoder`
  wins.** On the four datasets where some encoders had to be skipped
  (Amazon, kick, KDD upselling) or failed (speed dating), `LogitEncoder`
  settings take the top five ranks, led by its joint coefficients, ahead of
  scikit-learn's `TargetEncoder` and every `category_encoders` encoder.
  The best of those, `ce.Gray`, has a mean AUC 0.017 lower than
  `LogitEncoder`'s joint coefficients.
* **On datasets with few categories per column, it ties with the best.**
  On the nine datasets where every encoder ran, `ce.WOE` has the best mean
  rank (12.5), followed by `LogitEncoder`'s univariate log odds (13.6 with
  sklearn and 13.8 with statsmodels) and `ce.GLMM` (14.0).
  `LogitEncoder`'s joint log odds and coefficients have the highest mean
  AUC there (0.866, against 0.863 for `ce.WOE`). The top 20 encoders are
  within 0.01 AUC of each other on these datasets, so the differences are
  small.
* **Head to head, it splits the datasets.** The best of the 14
  `LogitEncoder` settings beats the best of the 23 `category_encoders`
  encoders on 14 of the 39 dataset and classifier pairs, ties on 8, and
  loses on 17, with a median difference of 0.000 AUC. Its wins are on
  adult, Amazon, churn, credit approval, KDD upselling, kick, and telco
  churn. Its largest losses (0.008 to 0.018 AUC) are on the three smallest
  datasets (colic, dresses sales, and credit-g, with 368 to 1,000 rows),
  where each cross-fitting fold's model is fit on only a few hundred rows.
* **Cross-fitting is what separates the supervised encoders.**
  `category_encoders`' target, m-estimate, James-Stein, count-target, and
  weight of evidence encoders encode their training rows with values fit on
  those same rows. They are among the best on the low-cardinality datasets,
  but on the high-cardinality ones they fall to ranks 15 to 20, with mean
  AUC 0.02 to 0.07 lower than `LogitEncoder`'s. The two encoders that
  cross-fit (`LogitEncoder` and scikit-learn's `TargetEncoder`) hold up.
* **Log odds are the best encoding.** Across all runs, the log odds have a
  mean rank of 13.6, the coefficients 15.4, and the marginal effects 16.3.
  In a univariate model the coefficients are the log odds minus the
  intercept, which changes from fold to fold when cross-fitting, adding
  noise that hurts gradient boosting most. The marginal effects squeeze
  large differences in log odds into small differences in probability.
* **Joint models beat univariate ones** with logistic regression and
  gradient boosting (mean ranks 12.1 against 14.3, and 15.2 against 18.6),
  but not with random forests (15.7 against 14.6). Adjusting each column
  for the others helps most when columns overlap, as they do in Amazon's
  role hierarchy. So `model = 'joint'` is the default.
* **Uncertainty columns help only with many categories.** Adding the
  standard error and count columns (`return_uncertainty = True`) raised
  the mean AUC of the log odds settings by about 0.002 on the four
  high-cardinality datasets, where those settings rank second and third,
  but lowered it by 0.004 (joint) or left it unchanged (univariate) on the
  others, where every category has plenty of rows. The one large gain
  (0.142 AUC) is the univariate model with logistic regression on
  tic-tac-toe, where the counts carry information that the univariate log
  odds miss.
* **The backends agree.** On the runs where both ran, sklearn and
  statsmodels encodings give AUCs that differ by 0.0005 on average (0.008
  at most). The statsmodels settings rank lower overall only because they
  are skipped on the high-cardinality datasets, where `LogitEncoder` does
  best.
* **It is slower than most encoders, but not by much.** The median time to
  fit and encode a fold is 0.6 to 1.4 seconds for `LogitEncoder` and 0.2
  to 0.7 seconds for most `category_encoders` encoders. Joint marginal
  effects are the slowest setting on columns with thousands of categories
  (35 seconds per fold on Amazon), since they average over every row for
  every category.
<!-- findings end -->

## Method

* **Datasets.** Thirteen binary classification datasets with categorical
  columns, from 3 categories per column (tic-tac-toe) to more than 8,000
  (KDD Cup 2009 upselling). Datasets with more than 20,000 rows are
  subsampled to 20,000, stratified by the outcome. The rarer class is the
  positive class.
* **Folds.** Five stratified folds, shared by every encoder. Each encoder is
  fit on four folds with `fit_transform` (so supervised encoders encode
  their training rows as they are designed to: `LogitEncoder` and
  scikit-learn's `TargetEncoder` cross-fit them, `LeaveOneOutEncoder` leaves
  each row out, and `CatBoostEncoder` encodes them in order) and encodes the
  fifth with `transform`.
* **Classifiers.** Each encoding is scored with three classifiers:
  `LogisticRegression` (after median imputation and standardization),
  `HistGradientBoostingClassifier`, and `RandomForestClassifier` with 100
  trees. Numeric columns pass through unchanged.
* **Settings.** Every encoder uses its default settings, with the
  categorical columns named in `cols`. `LogitEncoder` uses `C = 1.0`,
  `cv = 5`, and the most frequent category as the reference, with each
  setting's encoding, model, and backend in its name
  (`Logit.<encoding>.<model>.<backend>`). Two more settings
  (`...uncertainty`) add the standard error and count columns of
  `return_uncertainty = True` to the sklearn log odds settings.
* **Score.** The area under the ROC curve (AUC) on the held-out fold,
  averaged over the folds. Log loss is also saved in the results files.
* **Skipped runs.** Encoders that make one column per category are skipped
  when they would make more than 1,000 columns, and models with a dense
  design matrix (`LogitEncoder`'s statsmodels backend and `GLMMEncoder`)
  are skipped when they would have more than 1,000 dummies.

The code is in the repository's `benchmarks` folder, and the scores of every
fold are in `benchmarks/results`. To rerun the benchmarks (which download
about 50 MB from OpenML) and rebuild these tables:

```sh
uv run --group benchmarks python -m benchmarks.run
uv run --group benchmarks python -m benchmarks.report
```

## Results

<!-- benchmark results start -->

### Datasets

| Dataset                                         | Description                                                 |   Rows used |   Rows |   Categorical columns |   Most categories |   All categories |
|:------------------------------------------------|:------------------------------------------------------------|------------:|-------:|----------------------:|------------------:|-----------------:|
| [adult](https://www.openml.org/d/1590)          | Census income above $50,000                                 |      20,000 | 48,842 |                     8 |                42 |              102 |
| [amazon](https://www.openml.org/d/4135)         | Amazon employee access; thousands of IDs per column         |      20,000 | 32,769 |                     9 |             5,801 |           13,059 |
| [bank-marketing](https://www.openml.org/d/1461) | Term deposit subscriptions                                  |      20,000 | 45,211 |                     9 |                12 |               44 |
| [churn](https://www.openml.org/d/40701)         | Telecom churn, with state as a category                     |       5,000 |  5,000 |                     5 |                51 |               68 |
| [colic](https://www.openml.org/d/25)            | Horse colic surgery                                         |         368 |    368 |                    19 |                63 |              144 |
| [credit-approval](https://www.openml.org/d/29)  | Credit card applications                                    |         690 |    690 |                     9 |                15 |               45 |
| [credit-g](https://www.openml.org/d/31)         | German credit risk                                          |       1,000 |  1,000 |                    13 |                10 |               54 |
| [dresses-sales](https://www.openml.org/d/23381) | Dress attributes and sales                                  |         500 |    500 |                    11 |                25 |              164 |
| [kdd-upselling](https://www.openml.org/d/1114)  | KDD Cup 2009 upselling; 38 columns, up to 15,415 categories |      20,000 | 50,000 |                    38 |             8,348 |           42,348 |
| [kick](https://www.openml.org/d/41162)          | Bad used-car purchases; up to 1,063 models                  |      20,000 | 72,983 |                    18 |               837 |            1,932 |
| [speed-dating](https://www.openml.org/d/40536)  | Speed dating matches; 61 categorical columns                |       8,378 |  8,378 |                    61 |               260 |              444 |
| [telco-churn](https://www.openml.org/d/42178)   | IBM telco customer churn                                    |       7,043 |  7,043 |                    15 |                 4 |               41 |
| [tic-tac-toe](https://www.openml.org/d/50)      | Endgame boards; 9 three-level columns                       |         958 |    958 |                     9 |                 3 |               27 |

### Overall ranking

Encoders are ranked by mean AUC on each of the 13 datasets with each of the 3 classifiers (1 is best), and the ranks are averaged. An encoder skipped on a dataset is ranked only on the datasets it ran on, which flatters the one-column-per-category encoders, since they are skipped on the hardest (high-cardinality) datasets. "Mean AUC" has the same caveat.

|                                                 | Library           |   Mean rank |   Logistic regression |   Gradient boosting |   Random forest |   Mean AUC |   Median encode seconds |   Datasets run |
|:------------------------------------------------|:------------------|------------:|----------------------:|--------------------:|----------------:|-----------:|------------------------:|---------------:|
| `Logit.log_odds.joint.sklearn`                  | logit-encode      |        12.4 |                  11   |                12.1 |            14.3 |      0.85  |                    0.76 |             13 |
| `Logit.coefficient.joint.sklearn`               | logit-encode      |        12.7 |                  10.7 |                14   |            13.5 |      0.85  |                    0.76 |             13 |
| `Logit.log_odds.univariate.sklearn`             | logit-encode      |        12.8 |                  12.8 |                14.8 |            11   |      0.847 |                    1.3  |             13 |
| `sklearn.Target`                                | scikit-learn      |        13.7 |                  17.2 |                14.1 |             9.8 |      0.846 |                    0.15 |             13 |
| `Logit.log_odds.univariate.statsmodels`         | logit-encode      |        14   |                  14.3 |                16.9 |            10.7 |      0.851 |                    1.16 |             11 |
| `ce.WOE`                                        | category_encoders |        14.3 |                  17   |                14.7 |            11.2 |      0.841 |                    0.44 |             13 |
| `Logit.marginal_effect.joint.sklearn`           | logit-encode      |        14.3 |                  11.6 |                15.2 |            16.2 |      0.849 |                    1.33 |             13 |
| `Logit.log_odds.univariate.sklearn.uncertainty` | logit-encode      |        15.3 |                  15.1 |                16.7 |            14   |      0.848 |                    1.3  |             13 |
| `ce.GLMM`                                       | category_encoders |        15.3 |                  16.4 |                17.1 |            12.3 |      0.85  |                    3.5  |             11 |
| `Logit.log_odds.joint.statsmodels`              | logit-encode      |        15.6 |                  14.1 |                15.7 |            17.1 |      0.864 |                    1.09 |             10 |
| `Logit.coefficient.joint.statsmodels`           | logit-encode      |        15.8 |                  12.7 |                17.6 |            17.1 |      0.865 |                    1.01 |             10 |
| `ce.Gray`                                       | category_encoders |        16.1 |                  17.8 |                14.2 |            16.2 |      0.841 |                    0.54 |             13 |
| `Logit.coefficient.univariate.sklearn`          | logit-encode      |        16.2 |                  13   |                20   |            15.8 |      0.845 |                    1.39 |             13 |
| `ce.CountTarget`                                | category_encoders |        16.3 |                  18.4 |                16.1 |            14.5 |      0.832 |                    0.71 |             13 |
| `Logit.marginal_effect.joint.statsmodels`       | logit-encode      |        16.4 |                  13.6 |                18.2 |            17.3 |      0.864 |                    1.21 |             10 |
| `Logit.marginal_effect.univariate.sklearn`      | logit-encode      |        16.4 |                  15.2 |                17.8 |            16.3 |      0.845 |                    1.35 |             13 |
| `Logit.log_odds.joint.sklearn.uncertainty`      | logit-encode      |        16.6 |                  16.4 |                15.4 |            18.1 |      0.848 |                    0.62 |             13 |
| `ce.OneHot`                                     | category_encoders |        16.6 |                  20.1 |                15.3 |            14.4 |      0.861 |                    0.34 |             10 |
| `ce.Target`                                     | category_encoders |        16.8 |                  20.2 |                16.1 |            14.2 |      0.832 |                    0.57 |             13 |
| `ce.MultiHot`                                   | category_encoders |        16.9 |                  20.1 |                15.3 |            15.2 |      0.861 |                    0.17 |             10 |
| `Logit.coefficient.univariate.statsmodels`      | logit-encode      |        17.4 |                  14.3 |                20.9 |            17.1 |      0.849 |                    1.1  |             11 |
| `ce.Sum`                                        | category_encoders |        17.5 |                  18.1 |                15.8 |            18.7 |      0.862 |                    0.3  |             10 |
| `ce.MEstimate`                                  | category_encoders |        17.9 |                  21.3 |                17.5 |            14.8 |      0.829 |                    0.57 |             13 |
| `Logit.marginal_effect.univariate.statsmodels`  | logit-encode      |        18.4 |                  16.5 |                21.8 |            16.9 |      0.85  |                    1.19 |             11 |
| `ce.JamesStein`                                 | category_encoders |        18.6 |                  23.2 |                17.5 |            15   |      0.824 |                    0.63 |             13 |
| `ce.Polynomial`                                 | category_encoders |        19.1 |                  16.7 |                16   |            24.3 |      0.862 |                    0.39 |             10 |
| `ce.Helmert`                                    | category_encoders |        19.4 |                  20.4 |                15.8 |            22   |      0.859 |                    0.29 |             10 |
| `ce.BackwardDifference`                         | category_encoders |        20.3 |                  14.7 |                18.1 |            28.1 |      0.859 |                    0.29 |             10 |
| `ce.RankHot`                                    | category_encoders |        20.5 |                  15.5 |                18.7 |            27.3 |      0.86  |                    1.82 |             10 |
| `ce.CatBoost`                                   | category_encoders |        20.7 |                  20.5 |                21.5 |            20.2 |      0.818 |                    0.47 |             13 |
| `ce.Count`                                      | category_encoders |        21.2 |                  28.5 |                16.2 |            18.9 |      0.823 |                    0.64 |             13 |
| `ce.Ordinal`                                    | category_encoders |        21.3 |                  28.2 |                17.2 |            18.6 |      0.825 |                    0.33 |             13 |
| `ce.BaseN`                                      | category_encoders |        22.4 |                  22   |                21.1 |            24.2 |      0.836 |                    0.46 |             13 |
| `ce.Binary`                                     | category_encoders |        22.4 |                  22   |                21.1 |            24.2 |      0.836 |                    0.52 |             13 |
| `ce.Summary`                                    | category_encoders |        26.1 |                  25.2 |                26.5 |            26.5 |      0.797 |                    1.47 |             13 |
| `ce.Quantile`                                   | category_encoders |        28.8 |                  27   |                28.4 |            30.9 |      0.772 |                    0.61 |             13 |
| `ce.Hashing`                                    | category_encoders |        30   |                  29.1 |                29.5 |            31.3 |      0.792 |                    0.85 |             13 |
| `ce.LeaveOneOut`                                | category_encoders |        31.5 |                  24.8 |                35   |            34.5 |      0.652 |                    0.63 |             13 |

### Like-for-like rankings

These rankings compare each encoder only on datasets that every ranked encoder ran on.

**9 datasets where every encoder ran** (adult, bank-marketing, churn, colic, credit-approval, credit-g, dresses-sales, telco-churn, tic-tac-toe), with all three classifiers:

|                                                 |   Mean rank |   Mean AUC |
|:------------------------------------------------|------------:|-----------:|
| `ce.WOE`                                        |        12.5 |      0.863 |
| `Logit.log_odds.univariate.sklearn`             |        13.6 |      0.861 |
| `Logit.log_odds.univariate.statsmodels`         |        13.8 |      0.861 |
| `ce.GLMM`                                       |        14   |      0.862 |
| `Logit.log_odds.joint.sklearn`                  |        14.1 |      0.866 |
| `ce.CountTarget`                                |        14.4 |      0.86  |
| `sklearn.Target`                                |        15   |      0.861 |
| `ce.Target`                                     |        15.2 |      0.86  |
| `ce.MEstimate`                                  |        15.2 |      0.861 |
| `Logit.log_odds.joint.statsmodels`              |        15.3 |      0.865 |
| `Logit.coefficient.joint.sklearn`               |        15.6 |      0.866 |
| `Logit.coefficient.joint.statsmodels`           |        16   |      0.866 |
| `ce.JamesStein`                                 |        16.1 |      0.859 |
| `Logit.marginal_effect.joint.statsmodels`       |        16.2 |      0.865 |
| `Logit.marginal_effect.joint.sklearn`           |        16.5 |      0.865 |
| `ce.OneHot`                                     |        16.9 |      0.863 |
| `ce.MultiHot`                                   |        17.2 |      0.862 |
| `ce.Sum`                                        |        17.9 |      0.862 |
| `Logit.coefficient.univariate.statsmodels`      |        18   |      0.859 |
| `Logit.coefficient.univariate.sklearn`          |        18.2 |      0.859 |
| `Logit.log_odds.univariate.sklearn.uncertainty` |        18.3 |      0.862 |
| `ce.Polynomial`                                 |        18.4 |      0.863 |
| `Logit.marginal_effect.univariate.sklearn`      |        18.5 |      0.86  |
| `Logit.marginal_effect.univariate.statsmodels`  |        19   |      0.86  |
| `ce.Gray`                                       |        19.4 |      0.859 |
| `ce.Helmert`                                    |        19.6 |      0.859 |
| `Logit.log_odds.joint.sklearn.uncertainty`      |        20.4 |      0.861 |
| `ce.BackwardDifference`                         |        20.7 |      0.859 |
| `ce.RankHot`                                    |        20.7 |      0.86  |
| `ce.CatBoost`                                   |        22.9 |      0.821 |
| `ce.Count`                                      |        25.4 |      0.837 |
| `ce.Ordinal`                                    |        25.6 |      0.844 |
| `ce.BaseN`                                      |        26.6 |      0.855 |
| `ce.Binary`                                     |        26.6 |      0.855 |
| `ce.Summary`                                    |        27.4 |      0.816 |
| `ce.Quantile`                                   |        32.4 |      0.788 |
| `ce.Hashing`                                    |        33   |      0.819 |
| `ce.LeaveOneOut`                                |        34.4 |      0.665 |

**4 datasets with skipped or failed runs** (amazon, kdd-upselling, kick, speed-dating), with all three classifiers:

|                                                 |   Mean rank |   Mean AUC |
|:------------------------------------------------|------------:|-----------:|
| `Logit.coefficient.joint.sklearn`               |         5.2 |      0.816 |
| `Logit.log_odds.joint.sklearn.uncertainty`      |         5.9 |      0.817 |
| `Logit.log_odds.univariate.sklearn.uncertainty` |         6.3 |      0.816 |
| `Logit.log_odds.joint.sklearn`                  |         6.9 |      0.815 |
| `Logit.marginal_effect.joint.sklearn`           |         7.6 |      0.814 |
| `ce.Gray`                                       |         8.3 |      0.799 |
| `sklearn.Target`                                |         8.6 |      0.813 |
| `Logit.log_odds.univariate.sklearn`             |         8.7 |      0.814 |
| `Logit.marginal_effect.univariate.sklearn`      |         9.6 |      0.812 |
| `Logit.coefficient.univariate.sklearn`          |        10   |      0.813 |
| `ce.Count`                                      |        10.1 |      0.791 |
| `ce.Ordinal`                                    |        10.8 |      0.783 |
| `ce.Binary`                                     |        11   |      0.794 |
| `ce.BaseN`                                      |        11   |      0.794 |
| `ce.CatBoost`                                   |        12.4 |      0.811 |
| `ce.WOE`                                        |        15.3 |      0.794 |
| `ce.Target`                                     |        16.9 |      0.769 |
| `ce.CountTarget`                                |        17.2 |      0.769 |
| `ce.Quantile`                                   |        17.9 |      0.736 |
| `ce.Summary`                                    |        19.6 |      0.755 |
| `ce.Hashing`                                    |        19.8 |      0.731 |
| `ce.MEstimate`                                  |        20   |      0.757 |
| `ce.JamesStein`                                 |        20.2 |      0.746 |
| `ce.LeaveOneOut`                                |        20.7 |      0.621 |

### LogitEncoder settings

Mean rank (among all encoders) of the `LogitEncoder` runs with each encoding, model, and backend.

| Encoding        |   Logistic regression |   Gradient boosting |   Random forest |   All |
|:----------------|----------------------:|--------------------:|----------------:|------:|
| coefficient     |                  12.6 |                18   |            15.7 |  15.4 |
| log_odds        |                  12.9 |                14.7 |            13.1 |  13.6 |
| marginal_effect |                  14.1 |                18.1 |            16.6 |  16.3 |

| Model      |   Logistic regression |   Gradient boosting |   Random forest |   All |
|:-----------|----------------------:|--------------------:|----------------:|------:|
| joint      |                  12.1 |                15.2 |            15.7 |  14.4 |
| univariate |                  14.3 |                18.6 |            14.6 |  15.8 |

| Backend     |   Logistic regression |   Gradient boosting |   Random forest |   All |
|:------------|----------------------:|--------------------:|----------------:|------:|
| sklearn     |                  12.3 |                15.7 |            14.5 |  14.2 |
| statsmodels |                  14.3 |                18.6 |            16   |  16.3 |

### Uncertainty columns

The AUC with `return_uncertainty = True` (which adds each value's standard error and each category's count) minus the AUC without, on each dataset.

| Setting                             | Classifier          | Higher AUC   |   Mean difference |   Largest gain |   Largest loss |
|:------------------------------------|:--------------------|:-------------|------------------:|---------------:|---------------:|
| `Logit.log_odds.joint.sklearn`      | Logistic regression | 3 of 13      |           -0.0026 |         0.0012 |        -0.0172 |
| `Logit.log_odds.joint.sklearn`      | Gradient boosting   | 4 of 13      |           -0.0016 |         0.0238 |        -0.0389 |
| `Logit.log_odds.joint.sklearn`      | Random forest       | 5 of 13      |           -0.0024 |         0.0171 |        -0.0318 |
| `Logit.log_odds.univariate.sklearn` | Logistic regression | 6 of 13      |            0.009  |         0.142  |        -0.0144 |
| `Logit.log_odds.univariate.sklearn` | Gradient boosting   | 3 of 13      |           -0.0027 |         0.0052 |        -0.0215 |
| `Logit.log_odds.univariate.sklearn` | Random forest       | 5 of 13      |           -0.0035 |         0.0119 |        -0.0306 |

### Best LogitEncoder against the best category_encoders encoder

The best `LogitEncoder` setting beats the best `category_encoders` encoder in 14 of 39 dataset and classifier pairs (and ties in 8), with a median difference of +0.000 AUC. Picking the best of 14 settings after the fact flatters `LogitEncoder`, just as picking the best of 23 encoders flatters `category_encoders`.

| Dataset         | Classifier          | Best LogitEncoder                               |   AUC | Best category_encoders   |   AUC  |   Difference |
|:----------------|:--------------------|:------------------------------------------------|------:|:-------------------------|-------:|-------------:|
| tic-tac-toe     | Gradient boosting   | `Logit.log_odds.joint.sklearn`                  | 0.999 | `ce.Count`               |  1     |       -0.001 |
| tic-tac-toe     | Logistic regression | `Logit.log_odds.joint.sklearn`                  | 0.998 | `ce.Hashing`             |  0.998 |        0     |
| tic-tac-toe     | Random forest       | `Logit.log_odds.joint.sklearn`                  | 0.998 | `ce.MultiHot`            |  0.999 |       -0.001 |
| credit-approval | Gradient boosting   | `Logit.log_odds.joint.sklearn.uncertainty`      | 0.936 | `ce.Polynomial`          |  0.93  |        0.006 |
| credit-approval | Logistic regression | `Logit.log_odds.univariate.sklearn.uncertainty` | 0.928 | `ce.Gray`                |  0.928 |        0     |
| credit-approval | Random forest       | `Logit.log_odds.univariate.sklearn.uncertainty` | 0.934 | `ce.Gray`                |  0.934 |       -0     |
| credit-g        | Gradient boosting   | `Logit.log_odds.joint.sklearn.uncertainty`      | 0.786 | `ce.Helmert`             |  0.789 |       -0.002 |
| credit-g        | Logistic regression | `Logit.coefficient.univariate.sklearn`          | 0.779 | `ce.RankHot`             |  0.79  |       -0.01  |
| credit-g        | Random forest       | `Logit.marginal_effect.univariate.statsmodels`  | 0.789 | `ce.MultiHot`            |  0.798 |       -0.008 |
| dresses-sales   | Gradient boosting   | `Logit.log_odds.joint.sklearn`                  | 0.614 | `ce.WOE`                 |  0.615 |       -0.001 |
| dresses-sales   | Logistic regression | `Logit.log_odds.univariate.sklearn`             | 0.647 | `ce.GLMM`                |  0.657 |       -0.01  |
| dresses-sales   | Random forest       | `Logit.marginal_effect.univariate.sklearn`      | 0.644 | `ce.GLMM`                |  0.645 |       -0.001 |
| colic           | Gradient boosting   | `Logit.log_odds.joint.sklearn.uncertainty`      | 0.91  | `ce.WOE`                 |  0.918 |       -0.008 |
| colic           | Logistic regression | `Logit.marginal_effect.univariate.sklearn`      | 0.895 | `ce.Summary`             |  0.913 |       -0.018 |
| colic           | Random forest       | `Logit.log_odds.univariate.sklearn.uncertainty` | 0.916 | `ce.Summary`             |  0.93  |       -0.015 |
| churn           | Gradient boosting   | `Logit.log_odds.joint.sklearn`                  | 0.929 | `ce.Gray`                |  0.928 |        0.001 |
| churn           | Logistic regression | `Logit.log_odds.joint.sklearn`                  | 0.862 | `ce.CatBoost`            |  0.857 |        0.005 |
| churn           | Random forest       | `Logit.marginal_effect.joint.statsmodels`       | 0.923 | `ce.WOE`                 |  0.92  |        0.003 |
| telco-churn     | Gradient boosting   | `Logit.log_odds.joint.statsmodels`              | 0.839 | `ce.CountTarget`         |  0.837 |        0.002 |
| telco-churn     | Logistic regression | `Logit.log_odds.univariate.sklearn`             | 0.846 | `ce.WOE`                 |  0.846 |        0     |
| telco-churn     | Random forest       | `Logit.log_odds.univariate.sklearn`             | 0.838 | `ce.CatBoost`            |  0.832 |        0.006 |
| speed-dating    | Gradient boosting   | `Logit.marginal_effect.joint.sklearn`           | 0.868 | `ce.Quantile`            |  0.87  |       -0.003 |
| speed-dating    | Logistic regression | `Logit.log_odds.joint.sklearn`                  | 0.85  | `ce.Ordinal`             |  0.851 |       -0.001 |
| speed-dating    | Random forest       | `Logit.coefficient.joint.sklearn`               | 0.858 | `ce.Gray`                |  0.86  |       -0.002 |
| adult           | Gradient boosting   | `Logit.log_odds.joint.statsmodels`              | 0.926 | `ce.MEstimate`           |  0.925 |        0     |
| adult           | Logistic regression | `Logit.log_odds.joint.sklearn.uncertainty`      | 0.908 | `ce.BackwardDifference`  |  0.908 |       -0     |
| adult           | Random forest       | `Logit.log_odds.joint.statsmodels`              | 0.913 | `ce.CatBoost`            |  0.91  |        0.003 |
| bank-marketing  | Gradient boosting   | `Logit.marginal_effect.joint.sklearn`           | 0.929 | `ce.Polynomial`          |  0.932 |       -0.003 |
| bank-marketing  | Logistic regression | `Logit.marginal_effect.joint.statsmodels`       | 0.905 | `ce.Polynomial`          |  0.905 |       -0     |
| bank-marketing  | Random forest       | `Logit.coefficient.joint.statsmodels`           | 0.925 | `ce.Helmert`             |  0.926 |       -0.001 |
| amazon          | Gradient boosting   | `Logit.log_odds.univariate.sklearn.uncertainty` | 0.834 | `ce.CatBoost`            |  0.827 |        0.007 |
| amazon          | Logistic regression | `Logit.log_odds.joint.sklearn.uncertainty`      | 0.842 | `ce.CatBoost`            |  0.826 |        0.015 |
| amazon          | Random forest       | `Logit.log_odds.univariate.sklearn.uncertainty` | 0.82  | `ce.Gray`                |  0.829 |       -0.008 |
| kick            | Gradient boosting   | `Logit.log_odds.joint.sklearn.uncertainty`      | 0.76  | `ce.Gray`                |  0.761 |       -0     |
| kick            | Logistic regression | `Logit.log_odds.univariate.sklearn.uncertainty` | 0.766 | `ce.CatBoost`            |  0.763 |        0.003 |
| kick            | Random forest       | `Logit.log_odds.joint.sklearn.uncertainty`      | 0.745 | `ce.Gray`                |  0.743 |        0.003 |
| kdd-upselling   | Gradient boosting   | `Logit.log_odds.univariate.sklearn`             | 0.86  | `ce.Count`               |  0.857 |        0.003 |
| kdd-upselling   | Logistic regression | `Logit.log_odds.joint.sklearn`                  | 0.795 | `ce.Count`               |  0.793 |        0.002 |
| kdd-upselling   | Random forest       | `Logit.log_odds.joint.sklearn.uncertainty`      | 0.829 | `ce.CatBoost`            |  0.814 |        0.014 |

### AUC with logistic regression

Mean AUC over the folds. The best on each dataset is in bold, and "—" marks a skipped run.

|                                                 | Mean rank   | tic-tac-toe   | credit-approval   | credit-g   | dresses-sales   | colic     | churn     | telco-churn   | speed-dating   | adult     | bank-marketing   | amazon    | kick      | kdd-upselling   |
|:------------------------------------------------|:------------|:--------------|:------------------|:-----------|:----------------|:----------|:----------|:--------------|:---------------|:----------|:-----------------|:----------|:----------|:----------------|
| `Logit.coefficient.joint.sklearn`               | 10.7        | **0.998**     | 0.927             | 0.778      | 0.636           | 0.873     | 0.861     | 0.845         | 0.849          | 0.907     | 0.904            | 0.840     | 0.764     | **0.795**       |
| `Logit.log_odds.joint.sklearn`                  | 11          | **0.998**     | 0.927             | 0.774      | 0.637           | 0.870     | **0.862** | 0.845         | 0.850          | 0.907     | 0.904            | 0.840     | 0.764     | **0.795**       |
| `Logit.marginal_effect.joint.sklearn`           | 11.6        | 0.991         | 0.927             | 0.779      | 0.638           | 0.873     | **0.862** | 0.845         | 0.848          | 0.907     | **0.905**        | 0.835     | 0.763     | 0.794           |
| `Logit.coefficient.joint.statsmodels`           | 12.7        | **0.998**     | 0.927             | 0.778      | 0.636           | 0.873     | 0.861     | 0.845         | 0.849          | 0.907     | 0.904            | —         | —         | —               |
| `Logit.log_odds.univariate.sklearn`             | 12.8        | 0.820         | 0.927             | 0.779      | 0.647           | 0.892     | 0.861     | **0.846**     | 0.845          | 0.904     | 0.903            | 0.834     | 0.762     | 0.794           |
| `Logit.coefficient.univariate.sklearn`          | 13          | 0.820         | 0.927             | 0.779      | 0.646           | 0.894     | 0.861     | **0.846**     | 0.845          | 0.904     | 0.903            | 0.834     | 0.762     | 0.794           |
| `Logit.marginal_effect.joint.statsmodels`       | 13.6        | 0.991         | 0.927             | 0.779      | 0.639           | 0.873     | **0.862** | 0.845         | 0.848          | 0.907     | **0.905**        | —         | —         | —               |
| `Logit.log_odds.joint.statsmodels`              | 14.1        | **0.998**     | 0.927             | 0.774      | 0.636           | 0.870     | **0.862** | 0.845         | 0.850          | 0.907     | 0.904            | —         | —         | —               |
| `Logit.log_odds.univariate.statsmodels`         | 14.3        | 0.820         | 0.927             | 0.779      | 0.647           | 0.892     | 0.861     | **0.846**     | 0.845          | 0.904     | 0.903            | —         | 0.762     | —               |
| `Logit.coefficient.univariate.statsmodels`      | 14.3        | 0.820         | 0.927             | 0.779      | 0.646           | 0.894     | 0.861     | **0.846**     | 0.845          | 0.904     | 0.903            | —         | 0.762     | —               |
| `ce.BackwardDifference`                         | 14.7        | 0.992         | 0.921             | 0.788      | 0.627           | 0.862     | 0.854     | 0.845         | 0.846          | **0.908** | **0.905**        | —         | —         | —               |
| `Logit.log_odds.univariate.sklearn.uncertainty` | 15.1        | 0.962         | **0.928**         | 0.777      | 0.635           | 0.878     | 0.859     | 0.845         | 0.846          | 0.906     | 0.901            | 0.835     | **0.766** | 0.793           |
| `Logit.marginal_effect.univariate.sklearn`      | 15.2        | 0.819         | 0.927             | 0.777      | 0.647           | 0.895     | 0.861     | 0.845         | 0.843          | 0.903     | 0.903            | 0.828     | 0.763     | 0.793           |
| `ce.RankHot`                                    | 15.5        | 0.990         | 0.923             | **0.790**  | 0.631           | 0.865     | 0.852     | 0.845         | 0.843          | **0.908** | **0.905**        | —         | —         | —               |
| `ce.GLMM`                                       | 16.4        | 0.825         | 0.926             | 0.788      | **0.657**       | 0.888     | 0.856     | **0.846**     | 0.839          | 0.904     | 0.902            | —         | 0.748     | —               |
| `Logit.log_odds.joint.sklearn.uncertainty`      | 16.4        | 0.993         | 0.923             | 0.774      | 0.619           | 0.866     | 0.860     | 0.844         | 0.849          | **0.908** | 0.903            | **0.842** | 0.765     | 0.794           |
| `Logit.marginal_effect.univariate.statsmodels`  | 16.5        | 0.819         | 0.927             | 0.777      | 0.647           | 0.895     | 0.861     | 0.845         | 0.843          | 0.903     | 0.903            | —         | 0.763     | —               |
| `ce.Polynomial`                                 | 16.7        | 0.994         | 0.920             | 0.789      | 0.623           | 0.851     | 0.852     | 0.845         | 0.843          | **0.908** | **0.905**        | —         | —         | —               |
| `ce.WOE`                                        | 17          | 0.821         | 0.925             | 0.786      | 0.648           | 0.893     | 0.853     | **0.846**     | 0.839          | 0.904     | 0.902            | 0.780     | 0.747     | 0.742           |
| `sklearn.Target`                                | 17.2        | 0.819         | 0.927             | 0.776      | 0.620           | 0.899     | 0.860     | 0.845         | 0.843          | 0.904     | 0.903            | 0.820     | 0.763     | 0.791           |
| `ce.Gray`                                       | 17.8        | 0.990         | **0.928**         | 0.782      | 0.632           | 0.862     | 0.818     | 0.845         | 0.848          | 0.900     | 0.904            | 0.661     | 0.762     | 0.786           |
| `ce.Sum`                                        | 18.1        | 0.992         | 0.918             | 0.788      | 0.625           | 0.851     | 0.852     | 0.845         | 0.832          | **0.908** | **0.905**        | —         | —         | —               |
| `ce.CountTarget`                                | 18.4        | 0.819         | 0.926             | 0.788      | 0.647           | 0.883     | 0.850     | **0.846**     | 0.839          | 0.904     | 0.902            | 0.820     | 0.746     | 0.649           |
| `ce.MultiHot`                                   | 20.1        | 0.995         | 0.918             | 0.788      | 0.612           | 0.844     | 0.851     | 0.845         | 0.825          | 0.907     | **0.905**        | —         | —         | —               |
| `ce.OneHot`                                     | 20.1        | 0.995         | 0.918             | 0.788      | 0.612           | 0.844     | 0.851     | 0.845         | 0.825          | 0.907     | **0.905**        | —         | —         | —               |
| `ce.Target`                                     | 20.2        | 0.818         | 0.925             | 0.787      | 0.647           | 0.886     | 0.851     | 0.845         | 0.838          | 0.904     | 0.903            | 0.819     | 0.748     | 0.651           |
| `ce.Helmert`                                    | 20.4        | 0.994         | 0.919             | 0.788      | 0.611           | 0.849     | 0.852     | 0.845         | 0.824          | 0.907     | **0.905**        | —         | —         | —               |
| `ce.CatBoost`                                   | 20.5        | 0.745         | 0.924             | 0.761      | 0.635           | 0.909     | 0.857     | 0.844         | 0.843          | 0.903     | 0.903            | 0.826     | 0.763     | 0.792           |
| `ce.MEstimate`                                  | 21.3        | 0.818         | 0.925             | 0.783      | 0.631           | 0.890     | 0.855     | 0.845         | 0.838          | 0.904     | 0.903            | 0.798     | 0.739     | 0.627           |
| `ce.BaseN`                                      | 22          | 0.995         | 0.920             | 0.782      | 0.625           | 0.832     | 0.829     | 0.845         | 0.849          | 0.899     | 0.896            | 0.642     | 0.760     | 0.790           |
| `ce.Binary`                                     | 22          | 0.995         | 0.920             | 0.782      | 0.625           | 0.832     | 0.829     | 0.845         | 0.849          | 0.899     | 0.896            | 0.642     | 0.760     | 0.790           |
| `ce.JamesStein`                                 | 23.2        | 0.818         | 0.924             | 0.782      | 0.607           | 0.887     | 0.853     | 0.845         | 0.832          | 0.904     | 0.903            | 0.794     | 0.725     | 0.640           |
| `ce.LeaveOneOut`                                | 24.8        | 0.816         | 0.872             | 0.762      | 0.619           | 0.895     | 0.851     | 0.806         | 0.793          | 0.904     | 0.903            | 0.822     | 0.763     | 0.789           |
| `ce.Summary`                                    | 25.2        | 0.654         | 0.919             | 0.777      | 0.538           | **0.913** | 0.857     | 0.844         | 0.847          | 0.902     | 0.880            | 0.729     | 0.738     | 0.648           |
| `ce.Quantile`                                   | 27          | 0.671         | 0.926             | 0.681      | 0.640           | 0.885     | 0.744     | 0.813         | 0.844          | 0.828     | 0.859            | 0.617     | 0.745     | 0.651           |
| `ce.Ordinal`                                    | 28.2        | 0.731         | 0.919             | 0.721      | 0.568           | 0.863     | 0.818     | 0.844         | **0.851**      | 0.882     | 0.886            | 0.542     | 0.739     | 0.790           |
| `ce.Count`                                      | 28.5        | 0.594         | 0.913             | 0.724      | 0.551           | 0.846     | 0.811     | 0.844         | 0.849          | 0.884     | 0.876            | 0.596     | 0.750     | 0.793           |
| `ce.Hashing`                                    | 29.1        | **0.998**     | 0.883             | 0.705      | 0.627           | 0.713     | 0.726     | 0.830         | 0.844          | 0.878     | 0.868            | 0.527     | 0.693     | 0.716           |

### AUC with gradient boosting

Mean AUC over the folds. The best on each dataset is in bold, and "—" marks a skipped run.

|                                                 | Mean rank   | tic-tac-toe   | credit-approval   | credit-g   | dresses-sales   | colic     | churn     | telco-churn   | speed-dating   | adult     | bank-marketing   | amazon    | kick      | kdd-upselling   |
|:------------------------------------------------|:------------|:--------------|:------------------|:-----------|:----------------|:----------|:----------|:--------------|:---------------|:----------|:-----------------|:----------|:----------|:----------------|
| `Logit.log_odds.joint.sklearn`                  | 12.1        | 0.999         | 0.929             | 0.778      | 0.614           | 0.886     | **0.929** | 0.838         | 0.866          | 0.925     | 0.928            | 0.827     | 0.757     | 0.859           |
| `Logit.coefficient.joint.sklearn`               | 14          | 0.997         | 0.930             | 0.771      | 0.609           | 0.894     | 0.927     | 0.838         | 0.867          | 0.925     | 0.928            | 0.833     | 0.759     | 0.859           |
| `sklearn.Target`                                | 14.1        | 0.984         | 0.928             | 0.785      | 0.591           | **0.920** | 0.925     | 0.837         | 0.867          | **0.926** | 0.926            | 0.830     | 0.757     | 0.858           |
| `ce.Gray`                                       | 14.2        | **1.000**     | 0.929             | 0.782      | 0.580           | 0.895     | 0.928     | 0.834         | **0.870**      | 0.924     | 0.929            | 0.805     | **0.761** | 0.853           |
| `ce.WOE`                                        | 14.7        | 0.999         | 0.928             | 0.779      | **0.615**       | 0.918     | 0.922     | 0.837         | 0.855          | 0.925     | 0.929            | 0.822     | 0.749     | 0.821           |
| `Logit.log_odds.univariate.sklearn`             | 14.8        | 0.986         | 0.928             | 0.786      | 0.613           | 0.904     | 0.926     | 0.836         | 0.865          | 0.925     | 0.927            | 0.829     | 0.757     | **0.860**       |
| `Logit.marginal_effect.joint.sklearn`           | 15.2        | 0.998         | 0.929             | 0.777      | 0.592           | 0.889     | 0.927     | 0.837         | 0.868          | 0.924     | 0.929            | 0.828     | 0.758     | 0.857           |
| `ce.MultiHot`                                   | 15.3        | 0.999         | 0.928             | 0.786      | 0.583           | 0.904     | 0.918     | 0.835         | 0.869          | 0.925     | 0.931            | —         | —         | —               |
| `ce.OneHot`                                     | 15.3        | 0.999         | 0.928             | 0.786      | 0.583           | 0.904     | 0.918     | 0.835         | 0.869          | 0.925     | 0.931            | —         | —         | —               |
| `Logit.log_odds.joint.sklearn.uncertainty`      | 15.4        | 0.996         | **0.936**         | 0.786      | 0.575           | 0.910     | 0.913     | 0.837         | 0.865          | 0.924     | 0.928            | 0.826     | 0.760     | 0.858           |
| `Logit.log_odds.joint.statsmodels`              | 15.7        | 0.999         | 0.929             | 0.779      | 0.606           | 0.891     | 0.924     | **0.839**     | 0.864          | **0.926** | 0.928            | —         | —         | —               |
| `ce.Helmert`                                    | 15.8        | 0.999         | 0.929             | **0.789**  | 0.557           | 0.902     | 0.924     | 0.836         | 0.869          | 0.924     | 0.931            | —         | —         | —               |
| `ce.Sum`                                        | 15.8        | 0.999         | 0.928             | 0.786      | 0.583           | 0.904     | 0.918     | 0.835         | 0.869          | 0.925     | 0.931            | —         | —         | —               |
| `ce.Polynomial`                                 | 16          | 0.999         | 0.930             | **0.789**  | 0.593           | 0.913     | 0.918     | 0.833         | —              | 0.924     | **0.932**        | —         | —         | —               |
| `ce.Target`                                     | 16.1        | 0.999         | 0.928             | 0.788      | 0.578           | 0.915     | 0.921     | 0.837         | 0.862          | 0.925     | 0.929            | 0.798     | 0.739     | 0.669           |
| `ce.CountTarget`                                | 16.1        | 0.999         | 0.928             | 0.788      | 0.578           | 0.915     | 0.921     | 0.837         | 0.862          | 0.925     | 0.929            | 0.798     | 0.739     | 0.669           |
| `ce.Count`                                      | 16.2        | **1.000**     | 0.926             | 0.773      | 0.601           | 0.895     | 0.926     | 0.834         | 0.869          | 0.924     | 0.929            | 0.801     | 0.760     | 0.857           |
| `Logit.log_odds.univariate.sklearn.uncertainty` | 16.7        | 0.964         | 0.932             | 0.785      | 0.601           | 0.903     | 0.920     | 0.834         | 0.867          | 0.925     | 0.925            | **0.834** | 0.757     | 0.858           |
| `Logit.log_odds.univariate.statsmodels`         | 16.9        | 0.986         | 0.928             | 0.786      | 0.612           | 0.897     | 0.925     | 0.836         | 0.867          | 0.925     | 0.927            | —         | 0.756     | —               |
| `ce.GLMM`                                       | 17.1        | 0.999         | 0.928             | 0.783      | 0.607           | 0.898     | 0.922     | 0.837         | 0.858          | 0.925     | 0.928            | —         | 0.747     | —               |
| `ce.Ordinal`                                    | 17.2        | **1.000**     | 0.927             | 0.785      | 0.575           | 0.897     | 0.927     | 0.834         | 0.869          | 0.924     | 0.929            | 0.777     | 0.760     | 0.855           |
| `ce.JamesStein`                                 | 17.5        | 0.999         | 0.929             | 0.787      | 0.597           | 0.898     | 0.919     | 0.837         | 0.839          | 0.925     | 0.929            | 0.740     | 0.708     | 0.611           |
| `ce.MEstimate`                                  | 17.5        | 0.999         | 0.927             | 0.787      | 0.600           | 0.903     | 0.921     | 0.837         | 0.841          | 0.925     | 0.929            | 0.785     | 0.719     | 0.663           |
| `Logit.coefficient.joint.statsmodels`           | 17.6        | 0.997         | 0.930             | 0.771      | 0.609           | 0.889     | 0.924     | 0.838         | 0.867          | 0.925     | 0.928            | —         | —         | —               |
| `Logit.marginal_effect.univariate.sklearn`      | 17.8        | 0.986         | 0.927             | 0.781      | 0.609           | 0.900     | 0.925     | 0.837         | 0.867          | 0.924     | 0.925            | 0.827     | 0.759     | 0.858           |
| `ce.BackwardDifference`                         | 18.1        | **1.000**     | 0.927             | 0.785      | 0.571           | 0.895     | 0.927     | 0.834         | 0.869          | 0.924     | 0.929            | —         | —         | —               |
| `Logit.marginal_effect.joint.statsmodels`       | 18.2        | 0.998         | 0.929             | 0.774      | 0.589           | 0.891     | 0.926     | 0.837         | 0.866          | 0.925     | 0.928            | —         | —         | —               |
| `ce.RankHot`                                    | 18.7        | **1.000**     | 0.925             | 0.783      | 0.589           | 0.889     | 0.926     | 0.834         | 0.869          | 0.925     | 0.928            | —         | —         | —               |
| `Logit.coefficient.univariate.sklearn`          | 20          | 0.987         | 0.927             | 0.774      | 0.606           | 0.889     | 0.925     | 0.838         | 0.867          | 0.924     | 0.925            | 0.826     | 0.756     | 0.853           |
| `Logit.coefficient.univariate.statsmodels`      | 20.9        | 0.987         | 0.927             | 0.774      | 0.610           | 0.889     | 0.926     | 0.838         | 0.867          | 0.924     | 0.925            | —         | 0.756     | —               |
| `ce.Binary`                                     | 21.1        | 0.998         | 0.927             | 0.779      | 0.573           | 0.864     | 0.926     | 0.836         | 0.868          | 0.924     | 0.927            | 0.787     | 0.760     | 0.854           |
| `ce.BaseN`                                      | 21.1        | 0.998         | 0.927             | 0.779      | 0.573           | 0.864     | 0.926     | 0.836         | 0.868          | 0.924     | 0.927            | 0.787     | 0.760     | 0.854           |
| `ce.CatBoost`                                   | 21.5        | 0.623         | 0.927             | 0.772      | 0.609           | 0.916     | 0.924     | 0.836         | 0.860          | 0.923     | 0.923            | 0.827     | 0.755     | 0.857           |
| `Logit.marginal_effect.univariate.statsmodels`  | 21.8        | 0.986         | 0.927             | 0.781      | 0.609           | 0.900     | 0.923     | 0.837         | 0.867          | 0.924     | 0.925            | —         | 0.759     | —               |
| `ce.Summary`                                    | 26.5        | 0.654         | 0.923             | 0.776      | 0.564           | 0.909     | 0.925     | 0.834         | 0.865          | 0.924     | 0.904            | 0.732     | 0.736     | 0.772           |
| `ce.Quantile`                                   | 28.4        | 0.671         | 0.924             | 0.688      | 0.593           | 0.886     | 0.810     | 0.814         | **0.870**      | 0.868     | 0.894            | 0.620     | 0.745     | 0.802           |
| `ce.Hashing`                                    | 29.5        | 0.998         | 0.898             | 0.743      | 0.579           | 0.764     | 0.837     | 0.831         | 0.867          | 0.915     | 0.911            | 0.606     | 0.718     | 0.852           |
| `ce.LeaveOneOut`                                | 35          | 0.493         | 0.692             | 0.495      | 0.533           | 0.487     | 0.609     | 0.504         | 0.500          | 0.497     | 0.438            | 0.586     | 0.436     | 0.502           |

### AUC with random forest

Mean AUC over the folds. The best on each dataset is in bold, and "—" marks a skipped run.

|                                                 | Mean rank   | tic-tac-toe   | credit-approval   | credit-g   | dresses-sales   | colic     | churn     | telco-churn   | speed-dating   | adult     | bank-marketing   | amazon    | kick      | kdd-upselling   |
|:------------------------------------------------|:------------|:--------------|:------------------|:-----------|:----------------|:----------|:----------|:--------------|:---------------|:----------|:-----------------|:----------|:----------|:----------------|
| `sklearn.Target`                                | 9.8         | 0.982         | 0.932             | 0.792      | 0.631           | 0.929     | 0.920     | 0.836         | 0.858          | **0.913** | 0.924            | 0.812     | 0.741     | 0.814           |
| `Logit.log_odds.univariate.statsmodels`         | 10.7        | 0.979         | 0.933             | 0.789      | 0.640           | 0.914     | 0.922     | **0.838**     | 0.857          | 0.912     | 0.924            | —         | 0.741     | —               |
| `Logit.log_odds.univariate.sklearn`             | 11          | 0.979         | 0.933             | 0.789      | 0.640           | 0.914     | 0.922     | **0.838**     | 0.857          | 0.912     | 0.924            | 0.809     | 0.739     | 0.815           |
| `ce.WOE`                                        | 11.2        | **0.999**     | 0.932             | 0.794      | 0.636           | 0.922     | 0.920     | 0.827         | 0.858          | 0.905     | 0.925            | 0.801     | 0.737     | 0.773           |
| `ce.GLMM`                                       | 12.3        | **0.999**     | 0.931             | 0.793      | **0.645**       | 0.911     | 0.919     | 0.827         | 0.858          | 0.906     | 0.925            | —         | 0.737     | —               |
| `Logit.coefficient.joint.sklearn`               | 13.5        | 0.998         | 0.928             | 0.782      | 0.628           | 0.909     | 0.920     | 0.834         | 0.858          | 0.909     | 0.925            | 0.811     | 0.742     | 0.813           |
| `Logit.log_odds.univariate.sklearn.uncertainty` | 14          | 0.949         | **0.934**         | 0.780      | 0.623           | 0.916     | 0.920     | 0.834         | 0.854          | 0.911     | 0.921            | 0.820     | 0.743     | 0.821           |
| `ce.Target`                                     | 14.2        | **0.999**     | 0.932             | 0.797      | 0.611           | 0.918     | 0.918     | 0.827         | 0.857          | 0.906     | **0.926**        | 0.780     | 0.733     | 0.734           |
| `Logit.log_odds.joint.sklearn`                  | 14.3        | 0.998         | 0.928             | 0.789      | 0.596           | 0.915     | 0.918     | **0.838**     | 0.856          | **0.913** | 0.924            | 0.806     | 0.744     | 0.812           |
| `ce.OneHot`                                     | 14.4        | **0.999**     | 0.933             | **0.798**  | 0.612           | 0.910     | 0.917     | 0.822         | 0.859          | 0.900     | 0.925            | —         | —         | —               |
| `ce.CountTarget`                                | 14.5        | **0.999**     | 0.932             | 0.797      | 0.611           | 0.918     | 0.918     | 0.827         | 0.857          | 0.906     | **0.926**        | 0.780     | 0.733     | 0.733           |
| `ce.MEstimate`                                  | 14.8        | **0.999**     | 0.932             | 0.795      | 0.630           | 0.919     | 0.918     | 0.827         | 0.856          | 0.906     | **0.926**        | 0.762     | 0.732     | 0.727           |
| `ce.JamesStein`                                 | 15          | **0.999**     | 0.932             | 0.791      | 0.631           | 0.918     | 0.918     | 0.827         | 0.856          | 0.906     | **0.926**        | 0.747     | 0.734     | 0.728           |
| `ce.MultiHot`                                   | 15.2        | **0.999**     | **0.934**         | **0.798**  | 0.592           | 0.906     | 0.917     | 0.822         | **0.860**      | 0.901     | 0.925            | —         | —         | —               |
| `Logit.coefficient.univariate.sklearn`          | 15.8        | 0.974         | 0.932             | 0.788      | 0.639           | 0.914     | 0.917     | 0.832         | 0.858          | 0.909     | 0.923            | 0.808     | 0.740     | 0.808           |
| `Logit.marginal_effect.joint.sklearn`           | 16.2        | 0.997         | 0.929             | 0.776      | 0.623           | 0.907     | 0.922     | 0.835         | 0.855          | 0.909     | 0.924            | 0.813     | **0.745** | 0.809           |
| `ce.Gray`                                       | 16.2        | 0.988         | **0.934**         | 0.781      | 0.569           | 0.899     | 0.915     | 0.823         | **0.860**      | 0.902     | **0.926**        | **0.829** | 0.743     | 0.811           |
| `Logit.marginal_effect.univariate.sklearn`      | 16.3        | 0.971         | 0.931             | 0.789      | 0.644           | 0.915     | 0.914     | 0.834         | 0.857          | 0.909     | 0.923            | 0.803     | 0.739     | 0.805           |
| `Logit.marginal_effect.univariate.statsmodels`  | 16.9        | 0.971         | 0.931             | 0.789      | 0.644           | 0.915     | 0.914     | 0.834         | 0.857          | 0.909     | 0.923            | —         | 0.738     | —               |
| `Logit.coefficient.joint.statsmodels`           | 17.1        | 0.998         | 0.928             | 0.783      | 0.632           | 0.908     | 0.919     | 0.833         | 0.856          | 0.909     | 0.925            | —         | —         | —               |
| `Logit.coefficient.univariate.statsmodels`      | 17.1        | 0.974         | 0.932             | 0.788      | 0.640           | 0.914     | 0.916     | 0.832         | 0.858          | 0.909     | 0.923            | —         | 0.740     | —               |
| `Logit.log_odds.joint.statsmodels`              | 17.1        | 0.998         | 0.928             | 0.787      | 0.598           | 0.914     | 0.918     | 0.837         | 0.856          | **0.913** | 0.924            | —         | —         | —               |
| `Logit.marginal_effect.joint.statsmodels`       | 17.3        | 0.997         | 0.929             | 0.777      | 0.623           | 0.907     | **0.923** | 0.835         | 0.857          | 0.909     | 0.925            | —         | —         | —               |
| `Logit.log_odds.joint.sklearn.uncertainty`      | 18.1        | 0.966         | 0.929             | 0.776      | 0.602           | 0.900     | 0.918     | 0.836         | 0.851          | 0.911     | 0.922            | 0.820     | **0.745** | **0.829**       |
| `ce.Ordinal`                                    | 18.6        | 0.996         | 0.927             | 0.788      | 0.577           | 0.897     | 0.915     | 0.827         | **0.860**      | 0.904     | 0.925            | 0.796     | 0.741     | 0.813           |
| `ce.Sum`                                        | 18.7        | **0.999**     | 0.931             | 0.785      | 0.611           | 0.903     | 0.913     | 0.825         | 0.859          | 0.901     | **0.926**        | —         | —         | —               |
| `ce.Count`                                      | 18.9        | 0.995         | 0.930             | 0.789      | 0.567           | 0.906     | 0.917     | 0.827         | 0.855          | 0.903     | **0.926**        | 0.815     | 0.741     | 0.806           |
| `ce.CatBoost`                                   | 20.2        | 0.413         | 0.930             | 0.768      | 0.631           | 0.910     | 0.919     | 0.832         | 0.852          | 0.910     | 0.919            | 0.803     | 0.736     | 0.814           |
| `ce.Helmert`                                    | 22          | 0.996         | 0.927             | 0.792      | 0.570           | 0.896     | 0.915     | 0.824         | 0.858          | 0.898     | **0.926**        | —         | —         | —               |
| `ce.BaseN`                                      | 24.2        | 0.998         | 0.928             | 0.776      | 0.562           | 0.887     | 0.913     | 0.822         | 0.856          | 0.901     | 0.924            | 0.818     | 0.736     | 0.812           |
| `ce.Binary`                                     | 24.2        | 0.998         | 0.928             | 0.776      | 0.562           | 0.887     | 0.913     | 0.822         | 0.856          | 0.901     | 0.924            | 0.818     | 0.736     | 0.812           |
| `ce.Polynomial`                                 | 24.3        | **0.999**     | 0.924             | 0.790      | 0.598           | 0.924     | 0.907     | 0.823         | 0.849          | 0.891     | 0.924            | —         | —         | —               |
| `ce.Summary`                                    | 26.5        | 0.654         | 0.929             | 0.780      | 0.513           | **0.930** | 0.916     | 0.823         | 0.848          | 0.903     | 0.894            | 0.700     | 0.728     | 0.713           |
| `ce.RankHot`                                    | 27.3        | 0.985         | 0.930             | 0.797      | 0.563           | 0.889     | 0.912     | 0.822         | 0.856          | 0.895     | 0.923            | —         | —         | —               |
| `ce.BackwardDifference`                         | 28.1        | 0.994         | 0.924             | 0.773      | 0.566           | 0.889     | 0.917     | 0.826         | 0.854          | 0.896     | 0.925            | —         | —         | —               |
| `ce.Quantile`                                   | 30.9        | 0.671         | 0.928             | 0.704      | 0.608           | 0.900     | 0.804     | 0.777         | 0.851          | 0.822     | 0.879            | 0.619     | 0.731     | 0.737           |
| `ce.Hashing`                                    | 31.3        | 0.998         | 0.900             | 0.741      | 0.562           | 0.766     | 0.825     | 0.812         | 0.848          | 0.893     | 0.904            | 0.601     | 0.701     | 0.798           |
| `ce.LeaveOneOut`                                | 34.5        | 0.614         | 0.790             | 0.546      | 0.533           | 0.800     | 0.853     | 0.496         | 0.500          | 0.637     | 0.519            | 0.643     | 0.613     | 0.504           |

### Skipped runs

| Dataset       | Encoder                                        | Status   | Message                                                          |
|:--------------|:-----------------------------------------------|:---------|:-----------------------------------------------------------------|
| speed-dating  | `ce.Polynomial`                                | error    | ValueError: window shape cannot be larger than input array shape |
| amazon        | `Logit.coefficient.joint.statsmodels`          | skipped  | 13,059 dummies in a dense model (limit 1,000)                    |
| amazon        | `Logit.coefficient.univariate.statsmodels`     | skipped  | 5,801 dummies in a dense model (limit 1,000)                     |
| amazon        | `Logit.log_odds.joint.statsmodels`             | skipped  | 13,059 dummies in a dense model (limit 1,000)                    |
| amazon        | `Logit.log_odds.univariate.statsmodels`        | skipped  | 5,801 dummies in a dense model (limit 1,000)                     |
| amazon        | `Logit.marginal_effect.joint.statsmodels`      | skipped  | 13,059 dummies in a dense model (limit 1,000)                    |
| amazon        | `Logit.marginal_effect.univariate.statsmodels` | skipped  | 5,801 dummies in a dense model (limit 1,000)                     |
| amazon        | `ce.BackwardDifference`                        | skipped  | 13,059 columns (limit 1,000)                                     |
| amazon        | `ce.GLMM`                                      | skipped  | 5,801 dummies in a dense model (limit 1,000)                     |
| amazon        | `ce.Helmert`                                   | skipped  | 13,059 columns (limit 1,000)                                     |
| amazon        | `ce.MultiHot`                                  | skipped  | 13,059 columns (limit 1,000)                                     |
| amazon        | `ce.OneHot`                                    | skipped  | 13,059 columns (limit 1,000)                                     |
| amazon        | `ce.Polynomial`                                | skipped  | 13,059 columns (limit 1,000)                                     |
| amazon        | `ce.RankHot`                                   | skipped  | 13,059 columns (limit 1,000)                                     |
| amazon        | `ce.Sum`                                       | skipped  | 13,059 columns (limit 1,000)                                     |
| kick          | `Logit.coefficient.joint.statsmodels`          | skipped  | 1,932 dummies in a dense model (limit 1,000)                     |
| kick          | `Logit.log_odds.joint.statsmodels`             | skipped  | 1,932 dummies in a dense model (limit 1,000)                     |
| kick          | `Logit.marginal_effect.joint.statsmodels`      | skipped  | 1,932 dummies in a dense model (limit 1,000)                     |
| kick          | `ce.BackwardDifference`                        | skipped  | 1,932 columns (limit 1,000)                                      |
| kick          | `ce.Helmert`                                   | skipped  | 1,932 columns (limit 1,000)                                      |
| kick          | `ce.MultiHot`                                  | skipped  | 1,932 columns (limit 1,000)                                      |
| kick          | `ce.OneHot`                                    | skipped  | 1,932 columns (limit 1,000)                                      |
| kick          | `ce.Polynomial`                                | skipped  | 1,932 columns (limit 1,000)                                      |
| kick          | `ce.RankHot`                                   | skipped  | 1,932 columns (limit 1,000)                                      |
| kick          | `ce.Sum`                                       | skipped  | 1,932 columns (limit 1,000)                                      |
| kdd-upselling | `Logit.coefficient.joint.statsmodels`          | skipped  | 42,348 dummies in a dense model (limit 1,000)                    |
| kdd-upselling | `Logit.coefficient.univariate.statsmodels`     | skipped  | 8,348 dummies in a dense model (limit 1,000)                     |
| kdd-upselling | `Logit.log_odds.joint.statsmodels`             | skipped  | 42,348 dummies in a dense model (limit 1,000)                    |
| kdd-upselling | `Logit.log_odds.univariate.statsmodels`        | skipped  | 8,348 dummies in a dense model (limit 1,000)                     |
| kdd-upselling | `Logit.marginal_effect.joint.statsmodels`      | skipped  | 42,348 dummies in a dense model (limit 1,000)                    |
| kdd-upselling | `Logit.marginal_effect.univariate.statsmodels` | skipped  | 8,348 dummies in a dense model (limit 1,000)                     |
| kdd-upselling | `ce.BackwardDifference`                        | skipped  | 42,348 columns (limit 1,000)                                     |
| kdd-upselling | `ce.GLMM`                                      | skipped  | 8,348 dummies in a dense model (limit 1,000)                     |
| kdd-upselling | `ce.Helmert`                                   | skipped  | 42,348 columns (limit 1,000)                                     |
| kdd-upselling | `ce.MultiHot`                                  | skipped  | 42,348 columns (limit 1,000)                                     |
| kdd-upselling | `ce.OneHot`                                    | skipped  | 42,348 columns (limit 1,000)                                     |
| kdd-upselling | `ce.Polynomial`                                | skipped  | 42,348 columns (limit 1,000)                                     |
| kdd-upselling | `ce.RankHot`                                   | skipped  | 42,348 columns (limit 1,000)                                     |
| kdd-upselling | `ce.Sum`                                       | skipped  | 42,348 columns (limit 1,000)                                     |

<!-- benchmark results end -->
