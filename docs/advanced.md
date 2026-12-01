# Advanced User Guide

## The model

For the columns in a model (one column in a univariate model, all of them in
a joint model), each category except the column's reference category gets a
dummy. The logit model is

```text
log(P(y = 1) / P(y = 0)) = a + sum over columns j of b[j, category of row in j]
```

with `b` equal to 0 for reference categories. It is fit by minimizing the
summed log loss plus `1 / C` times the elastic net penalty
`l1_ratio * |b| + (1 - l1_ratio) / 2 * b'b`. The intercept `a` is not
penalized.

For a column `j` and category `l`, let `base(i)` be row `i`'s linear
predictor without column `j`'s term. Then:

* `coefficient` is `b[j, l]`,
* `log_odds` is `b[j, l]` plus the average of `base(i)` over the training
  rows, and
* `marginal_effect` is the average over the training rows of
  `expit(base(i) + b[j, l]) - expit(base(i))`.

The marginal effect is the average discrete change in the probability of the
outcome from setting column `j` to category `l` rather than to the reference
category, with the other columns as observed. This is the effect that
Stata's `margins, dydx()` reports for a factor variable. It differs from
statsmodels' `get_margeff(dummy = True)` on hand-made dummies, which changes
one dummy at a time and so, for rows in another non-reference category,
compares rows with two categories switched on at once. The two agree for
two-category columns.

## Aggregated fitting

A logit model's log likelihood is a sum over rows, and rows with the same
categories and outcome contribute the same term. So the model is fit on the
distinct combinations of category codes and outcome, weighted by their
counts. This gives exactly the same estimates as fitting on every row, and
it is much faster when the categories repeat: a univariate model of a column
with `k` categories never has more than `2k` rows, whatever the size of the
data.

scikit-learn's SAGA solver, which fits L1 penalties, takes smaller steps the
larger the largest sample weight is, and it diverges on large frequency
weights. So the weights are divided by their largest value, and `C` is
multiplied by it, which leaves the objective unchanged. statsmodels' elastic
net divides the log likelihood by the number of (distinct) rows rather than
by the summed weights, so its penalty is scaled to match scikit-learn's.

## Parallel fitting

`n_jobs` fits the univariate models of the columns, and the models of the
cross-fitting folds, in parallel with joblib. Use it with a
`joblib.parallel_config` context to choose the backend.

## scikit-learn compatibility

`LogitEncoder` subclasses `logit_encode.utils.BaseEncoder` and
`SupervisedTransformerMixin`, which mirror the classes of the same names in
`category_encoders.utils` but follow scikit-learn's estimator contract:

* `__init__` only stores the parameters, and `fit` never changes them (the
  columns that were encoded are in `cols_`).
* Fitted attributes end with an underscore (`mapping_`, `ordinal_encoder_`,
  `classes_`, `n_iter_`, `cols_`, `invariant_cols_`, `n_features_in_`, and
  `feature_names_in_`).
* Inputs are validated as scikit-learn validates them, with the same error
  messages, and a DataFrame's column names are checked between `fit` and
  `transform`.
* `get_feature_names_out` and `set_output` work, so it can be used in a
  `ColumnTransformer` with pandas output.

The test suite runs scikit-learn's `check_estimator` on several settings.
With cross-fitting on, two checks are expected to fail because they compare
`fit_transform` with `fit().transform()`, which differ by design (as they do
for scikit-learn's own `TargetEncoder`).

Unlike `category_encoders`, `LogitEncoder` does not accept extra columns in
`transform` that were not seen in `fit`, since scikit-learn requires the
same columns.
