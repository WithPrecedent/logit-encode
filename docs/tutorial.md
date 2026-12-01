# Tutorial

## Encoding categories

`LogitEncoder` replaces each category with a value from a logit model of a
binary outcome. Fit it on the training data and its outcome, then encode new
data:

```python
import pandas as pd

from logit_encode import LogitEncoder

X = pd.DataFrame({
    'color': ['red', 'blue', 'red', 'green', 'blue', 'red'] * 50,
    'size': ['S', 'M', 'L', 'M', 'S', 'L'] * 50,
    'price': range(300)})
y = pd.Series([1, 0, 1, 0, 0, 1] * 50)

encoder = LogitEncoder()
train = encoder.fit_transform(X, y)
test = encoder.transform(X.head())
```

By default, every object, string, categorical, and boolean column is
encoded, and other columns (here, `price`) pass through unchanged. Name the
columns to encode with `cols`, or pass `cols = 'all'` to encode every column.

## Choosing an encoding

`encoding` picks the value that replaces each category:

| `encoding` | Value | Scale |
| --- | --- | --- |
| `'log_odds'` (default) | The average log odds of the outcome for rows in the category. In a univariate model, the intercept plus the category's coefficient. | log odds |
| `'coefficient'` | The category's coefficient: the log odds ratio of the outcome for the category against the reference category, which is 0. | log odds ratio |
| `'marginal_effect'` | The average change in the probability of the outcome from moving a row from the reference category to the category. | probability |

Within a univariate model, the log odds and the coefficients differ only by
a constant (the intercept), so tree models split them the same way. The
marginal effects are an increasing function of the coefficients, so tree
models also split them the same way. The encodings differ most for linear
models, which treat the log odds and coefficients as linear in the log odds
of the outcome, and the marginal effects as linear in its probability.

Without a penalty (`C = None`), a univariate model's values have closed
forms. With `p` the share of a category's rows with the outcome and `p_ref`
the reference category's share:

* log odds: `log(p / (1 - p))`,
* coefficient: `log(p / (1 - p)) - log(p_ref / (1 - p_ref))`, and
* marginal effect: `p - p_ref`.

So an unpenalized univariate log odds encoding is target encoding on the log
odds scale. The penalty is what makes the logit model useful: it shrinks the
coefficients of rare categories toward the reference category.

## Univariate or joint models

With `model = 'univariate'` (the default), each column gets its own logit
model, so a category's value describes the outcome among all rows with that
category. With `model = 'joint'`, one logit model has every column's dummies,
so a category's value is adjusted for the other columns. For example, if
large items are often red and large items often have the outcome, a
univariate model credits red for some of the effect of size, while a joint
model does not.

In a joint model, a category's log odds is its coefficient plus the average
linear predictor of the other columns, and its marginal effect is averaged
over the rows with the other columns as observed.

## Penalties

`C` is the inverse strength of the penalty on the coefficients, as in
scikit-learn's `LogisticRegression`: smaller values shrink more. `l1_ratio`
is the share of the penalty that is L1 (lasso) rather than L2 (ridge). An L1
penalty sets the coefficients of weak categories to exactly 0, merging them
with the reference category. `C = None` fits an unpenalized model, whose
coefficients for categories with only one outcome grow without bound.

## Reference categories

Coefficients and marginal effects are relative to each column's reference
category, which gets 0. `reference = 'most_frequent'` (the default) uses the
category with the most rows, which keeps the estimates stable. `reference =
'first'` uses the first category seen in the training data. `reference =
None` gives every category a dummy, so the coefficients are relative to the
intercept and the penalty shrinks every category toward a common center
rather than toward one category.

## Cross-fitting

A category's value comes from the outcomes of the rows in that category. If
a training row is encoded with a model that saw its own outcome, the
encoding leaks the outcome, and a classifier trained on it overfits,
especially for rare categories. So `fit_transform` cross-fits: the training
rows are split into `cv` folds (5 by default), and each fold is encoded with
a model fit on the other folds. `transform` on new data uses the model fit
on all of the training data.

As in `category_encoders`, passing `y` to `transform` marks the data as
training data, so `transform(X, y)` cross-fits too, and
`fit(X, y).transform(X)` does not. Set `cv = None` to turn cross-fitting off.

## Missing and unknown categories

`handle_missing` and `handle_unknown` work as in `category_encoders`:

* `'value'` (the default) treats missing values as a category of their own,
  and encodes unknown categories (and missing values, if there were none in
  the training data) with the prior: the column's average encoded value over
  the training rows.
* `'return_nan'` encodes them as missing values.
* `'error'` raises an error.
* A number encodes them with that number.

## Backends

`backend = 'sklearn'` (the default) fits the model with scikit-learn's
`LogisticRegression` on a sparse design matrix. `backend = 'statsmodels'`
fits the same model with statsmodels' `GLM` (binomial family, logit link) on
a dense design matrix. Both minimize the same penalized log loss, so they
give the same encodings up to the solvers' tolerances. The sklearn backend
is much faster for columns with many categories; the statsmodels backend is
there for users whose workflows are built on statsmodels.

## Inspecting the encodings

After fitting, `mapping_` holds, for each encoded column, a series from each
category's ordinal code to its value, and `ordinal_encoder_.category_mapping`
holds the codes:

```python
codes = encoder.ordinal_encoder_.category_mapping[0]['mapping']
values = codes.map(encoder.mapping_['color'])
```
