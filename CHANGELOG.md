# Changelog

All notable changes to this project will be documented in this file.

<!-- insertion marker -->

## 0.1.0

* Added `LogitEncoder`, which encodes categorical features with the log
  odds, coefficients, or marginal effects from a logit model of a binary
  outcome.
  * Univariate (one model per column) and joint (one model for all columns)
    models.
  * scikit-learn and statsmodels backends, which minimize the same
    penalized log loss.
  * L2, L1, and elastic net penalties, and a choice of reference category.
  * Cross-fitting of the training rows in `fit_transform`, as in
    scikit-learn's `TargetEncoder`.
  * The `category_encoders` options for columns, invariant columns, output
    type, and missing and unknown categories.
  * Passes scikit-learn's `check_estimator`.
* Added `logit_encode.utils.BaseEncoder` and `SupervisedTransformerMixin`,
  which mirror `category_encoders`' base classes but follow scikit-learn's
  estimator contract.
* Added benchmarks against every `category_encoders` encoder and
  scikit-learn's `TargetEncoder` on 13 OpenML datasets, with the results in
  the documentation.

## 0.0.1

* Initial commit
