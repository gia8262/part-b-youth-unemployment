"""Modelling helpers shared by 04_models_stage1.py and 05_models_stage2.py.

Nothing here reads or writes files. The module defines
  - the five model families of the design as scikit-learn pipelines (OLS, LASSO,
    decision tree, random forest, gradient boosting), each with the country
    encoding that suits it: one-hot for the linear models, ordinal code for
    tree and forest, native categorical for gradient boosting;
  - the two baselines (persistence and country mean of the training years);
  - the metrics (RMSE, MAE, R squared), the bootstrap interval of an RMSE
    difference and the table row that describes both error directions (with recall
    and precision for the high-need regions);
  - hyperparameter tuning on a validation set or by GroupKFold, GroupKFold
    evaluation by region, and the rule that picks the preferred model.

Random seed 42 everywhere.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from utils import LAGGED_TARGET_COLUMN, RANDOM_SEED, STRUCTURAL_FEATURES

# In GroupKFold the five single-region countries (CY, EE, LU, LV, MT) are absent from the
# training fold when their region is held out. scikit-learn warns about the unknown
# category on every prediction; that is expected here. What happens to such a region:
#   linear models   all country dummies are zero, so it is predicted with the effect of the
#                   reference country (the first in alphabetical order);
#   tree, forest    the country code is -1, below every known code;
#   boosting        the country is treated as missing.
# The temporal test is not affected: every test country is in the training years.
warnings.filterwarnings("ignore", message="Found unknown categories", category=UserWarning)

# Rules shared by Stage 1 and Stage 2.
TIE_TOLERANCE = 0.05          # models within this many points of the lowest test RMSE count as tied
PERMUTATION_REPEATS = 30      # shuffles per feature for permutation importance
# Partial dependence: a feature is varied over this part of its range, on this many grid points.
PARTIAL_DEPENDENCE_PERCENTILES = (0.05, 0.95)
PARTIAL_DEPENDENCE_GRID_POINTS = 40
LARGE_ERROR_THRESHOLD = 3.0   # points; a miss larger than this counts as a large error
# Column names of the two large-error counts, built from the threshold so that they stay true.
LARGE_UNDER_COLUMN = f"under_by_more_than_{LARGE_ERROR_THRESHOLD:g}_points"
LARGE_OVER_COLUMN = f"over_by_more_than_{LARGE_ERROR_THRESHOLD:g}_points"
SIGNIFICANCE_LEVEL = 0.05     # for the regression tests and for the 95% bootstrap intervals
VIF_THRESHOLD = 10.0          # a variance inflation factor above 10 indicates high multicollinearity
HIGH_NEED_QUANTILE = 0.75     # the quarter of region-years with the highest actual rates is "high need"
SMALL_POPULATION_THRESHOLD = 500_000   # residents; below this a regional survey estimate is noisy
BOOTSTRAP_REPETITIONS = 2000

# A random forest's test RMSE varies a little with the random seed, and the more trees the
# less. Every forest that is evaluated or reported has 2,000 trees to limit that variation
# (05_models_stage2.py measures it for the preferred forest). The grid search uses 500
# trees per candidate to keep the run time down.
FOREST_TREES = 2000
FOREST_TREES_TUNING = 500
SEED_CHECK_REPETITIONS = 10   # other seeds with which a preferred forest is refitted

# Model keys in order of interpretability (most interpretable first). The order is
# the tiebreaker when two models have practically the same test RMSE.
MODEL_KEYS = ["ols", "lasso", "decision_tree", "random_forest", "gradient_boosting"]
MODEL_LABELS = {
    "ols": "Linear regression (OLS)",
    "lasso": "LASSO",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
    "persistence": "Baseline B1: persistence",
    "country_mean": "Baseline B2: country mean",
}
LINEAR_MODELS = ("ols", "lasso")

# Numeric predictors of the two Stage 1 specifications. 'country' is added to both as a
# categorical feature. Stage 2 leaves out year and the COVID flag (one training year).
STAGE1_SPECIFICATIONS = {
    "structural": STRUCTURAL_FEATURES + ["year", "covid_flag"],
    "autoregressive": STRUCTURAL_FEATURES + ["year", "covid_flag", LAGGED_TARGET_COLUMN],
}

# Hyperparameter grids for the Stage 1 panel (about 1,500 training rows).
STAGE1_PARAMETER_GRIDS = {
    "ols": {},
    "lasso": {"alpha": [float(alpha) for alpha in np.round(np.logspace(-3, 0.5, 30), 5)]},
    "decision_tree": {"max_depth": [2, 3, 4, 5, 6, 8, 10, 12], "min_samples_leaf": [5, 10, 20, 40]},
    "random_forest": {"max_features": [0.1, 0.2, 0.3, 0.5, 0.8, 1.0], "min_samples_leaf": [1, 3, 5, 10]},
    "gradient_boosting": {
        "learning_rate": [0.01, 0.03, 0.1], "max_iter": [100, 200, 500], "max_leaf_nodes": [8, 16, 31],
        "min_samples_leaf": [10, 20], "l2_regularization": [0.0, 1.0],
    },
}
# Smaller grids for the Stage 2 sample (about 200 training rows).
STAGE2_PARAMETER_GRIDS = {
    "ols": {},
    "lasso": {"alpha": [float(alpha) for alpha in np.round(np.logspace(-3, 0.5, 30), 5)]},
    "decision_tree": {"max_depth": [2, 3, 4, 5, 6], "min_samples_leaf": [5, 10, 20]},
    "random_forest": {"max_features": [0.3, 0.5, 1.0], "min_samples_leaf": [1, 3, 5]},
    "gradient_boosting": {
        "learning_rate": [0.03, 0.1], "max_iter": [100, 300], "max_leaf_nodes": [4, 8],
        "min_samples_leaf": [5, 10], "l2_regularization": [0.0, 1.0],
    },
}


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def regression_metrics(actual, predicted) -> dict:
    """RMSE and MAE in percentage points of the target, and R squared."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }


def bootstrap_rmse_difference(actual, predicted, reference_predicted, groups,
                              repetitions: int = BOOTSTRAP_REPETITIONS) -> tuple[float, float]:
    """95% bootstrap interval of RMSE(model) - RMSE(reference) on the same rows.

    Regions (not single rows) are resampled with replacement, because the two test
    years of one region are not independent. An interval entirely below zero means
    the model is significantly better than the reference at the 5% level: it has the
    lower RMSE in at least 97.5% of the redrawn test sets.
    """
    actual, predicted, reference_predicted = map(np.asarray, (actual, predicted, reference_predicted))
    groups = np.asarray(groups)
    unique_groups = np.unique(groups)
    rows_of_group = {group: np.flatnonzero(groups == group) for group in unique_groups}
    random_generator = np.random.default_rng(RANDOM_SEED)
    differences = np.empty(repetitions)
    for repetition in range(repetitions):
        sampled_groups = random_generator.choice(unique_groups, size=len(unique_groups), replace=True)
        index = np.concatenate([rows_of_group[group] for group in sampled_groups])
        differences[repetition] = (np.sqrt(np.mean((actual[index] - predicted[index]) ** 2))
                                   - np.sqrt(np.mean((actual[index] - reference_predicted[index]) ** 2)))
    low, high = np.percentile(differences, [2.5, 97.5])
    return float(low), float(high)


def error_direction_row(label: str, actual: np.ndarray, predicted: np.ndarray, high_need_threshold: float) -> dict:
    """Both error directions of one model on a test set, as a table row.

    residual = actual - predicted, so a positive residual is an UNDER-prediction: the
    region is worse off than predicted and could miss funding.

    'High need' means an actual rate of at least high_need_threshold. Two ways of flagging
    regions are reported, because they answer different questions:
      - predicted rate at or above the same threshold: what a fixed eligibility line would
        do; a model that predicts too low on average flags fewer regions;
      - the same number of regions as there are high-need ones, taken from the top of the
        predictions: how well the model ranks regions, whatever its average level.

    The fixed line gives a confusion matrix (high need yes/no against flagged yes/no), so
    the row also holds recall (share of the high-need region-years that are flagged) and
    precision (share of the flagged region-years that are high need).
    """
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    # Rounded to nine decimals: 8.3 - 5.3 is 3.000000000000001 in floating-point arithmetic and
    # would otherwise be counted as a miss of more than 3 points.
    residual = np.round(actual - predicted, 9)
    under, over = residual[residual > 0], residual[residual < 0]
    is_high_need, flagged = actual >= high_need_threshold, predicted >= high_need_threshold
    highest_predictions = np.argsort(-predicted, kind="stable")[:int(is_high_need.sum())]
    correctly_flagged = int((is_high_need & flagged).sum())
    return {
        "model": label, "n": len(residual), "mean_error_bias": residual.mean(),
        "under_predicted_n": len(under), "under_predicted_pct": 100 * len(under) / len(residual),
        "mean_under_prediction": under.mean() if len(under) else 0.0,
        LARGE_UNDER_COLUMN: int((residual > LARGE_ERROR_THRESHOLD).sum()),
        "largest_under_prediction": residual.max(),
        "over_predicted_n": len(over), "over_predicted_pct": 100 * len(over) / len(residual),
        "mean_over_prediction": -over.mean() if len(over) else 0.0,
        LARGE_OVER_COLUMN: int((residual < -LARGE_ERROR_THRESHOLD).sum()),
        "largest_over_prediction": -residual.min(),
        "rmse_high_need_regions": float(np.sqrt(np.mean(residual[is_high_need] ** 2))),
        "rmse_other_regions": float(np.sqrt(np.mean(residual[~is_high_need] ** 2))),
        "high_need_region_years": int(is_high_need.sum()),
        "high_need_correctly_flagged": correctly_flagged,
        "high_need_missed": int((is_high_need & ~flagged).sum()),
        "false_alarms": int((~is_high_need & flagged).sum()),
        "recall_pct": 100 * correctly_flagged / max(int(is_high_need.sum()), 1),
        "precision_pct": 100 * correctly_flagged / max(int(flagged.sum()), 1),
        "high_need_among_top_predictions": int(is_high_need[highest_predictions].sum()),
    }


def lowest_rate_in_high_need_group(threshold: float) -> float:
    """The smallest published rate that counts as high need, for use in a sentence.

    The threshold is a quantile such as 17.025, and rates are published with one decimal,
    so the group starts at 17.1%: writing 'at least 17.0%' would include rates that are not in it.
    """
    return math.ceil(round(threshold * 10, 6)) / 10


def rank_by_importance(importance_table: pd.DataFrame) -> pd.DataFrame:
    """Sort a permutation-importance table from the most to the least important feature and add the rank.

    Importances are compared after rounding to six decimals and equal ones are ordered by
    feature name. Two features that do not matter at all (a flag that is constant in the test
    years, for example) would otherwise swap places from run to run on differences of 1e-16.
    """
    ordered = (importance_table.assign(sort_key=importance_table["rmse_increase"].round(6))
               .sort_values(["sort_key", "feature"], ascending=[False, True])
               .drop(columns="sort_key").reset_index(drop=True))
    ordered["rank"] = ordered.index + 1
    return ordered


# --------------------------------------------------------------------------- #
# Pipelines
# --------------------------------------------------------------------------- #
def build_pipeline(model_key: str, numeric_features: list[str], categorical_features: list[str],
                   parameters: dict | None = None, for_tuning: bool = False) -> Pipeline:
    """Return an unfitted pipeline (preprocessing + estimator) for one model family.

    numeric_features      lag-1 predictors, year, COVID flag, ...
    categorical_features  'country' and, in Stage 2, the AI granularity flag
    for_tuning            True inside a grid search: a random forest then has
                          FOREST_TREES_TUNING trees instead of FOREST_TREES
    """
    parameters = dict(parameters or {})

    if model_key in LINEAR_MODELS:
        # Standardised numeric features (needed for LASSO, harmless for OLS predictions)
        # and one-hot categories with the first level as reference.
        transformers = [("numeric", StandardScaler(), numeric_features)]
        if categorical_features:
            transformers.append(
                ("categorical", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                 categorical_features))
        estimator = (LinearRegression() if model_key == "ols"
                     else Lasso(max_iter=100_000, random_state=RANDOM_SEED, **parameters))
        return Pipeline([("preprocess", ColumnTransformer(transformers)), ("model", estimator)])

    # Tree models: numeric features as they are, categories as ordinal codes.
    is_boosting = model_key == "gradient_boosting"
    transformers = [("numeric", "passthrough", numeric_features)]
    if categorical_features:
        # An unseen category becomes missing for gradient boosting (handled natively)
        # and -1 for tree and forest.
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value",
                                 unknown_value=np.nan if is_boosting else -1)
        transformers.append(("categorical", encoder, categorical_features))
    preprocess = ColumnTransformer(transformers)

    if model_key == "decision_tree":
        estimator = DecisionTreeRegressor(random_state=RANDOM_SEED, **parameters)
    elif model_key == "random_forest":
        estimator = RandomForestRegressor(n_estimators=FOREST_TREES_TUNING if for_tuning else FOREST_TREES,
                                          random_state=RANDOM_SEED, n_jobs=-1, **parameters)
    elif is_boosting:
        categorical_positions = list(range(len(numeric_features), len(numeric_features) + len(categorical_features)))
        estimator = HistGradientBoostingRegressor(
            random_state=RANDOM_SEED, early_stopping=False,
            categorical_features=categorical_positions or None, **parameters)
    else:
        raise ValueError(f"unknown model key: {model_key}")
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def fit_and_predict(model_key: str, parameters: dict, numeric_features: list[str], categorical_features: list[str],
                    fit_rows: pd.DataFrame, predict_rows: pd.DataFrame, target_column: str) -> tuple[Pipeline, np.ndarray]:
    """Fit one model with fixed parameters on 'fit_rows' and predict 'predict_rows'.

    Returns the fitted pipeline and the predictions. Scaling and encoding are part of the
    pipeline, so they are learned from the fit rows only.
    """
    feature_columns = numeric_features + categorical_features
    pipeline = build_pipeline(model_key, numeric_features, categorical_features, parameters)
    pipeline.fit(fit_rows[feature_columns], fit_rows[target_column])
    return pipeline, pipeline.predict(predict_rows[feature_columns])


def transformed_feature_names(pipeline: Pipeline) -> list[str]:
    """Column names after preprocessing (e.g. 'country_BE' for one-hot levels)."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    return [name.split("__", 1)[1] for name in names]


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
def persistence_prediction(rows: pd.DataFrame, lagged_target_column: str) -> np.ndarray:
    """Baseline B1: predict the target in t with its value in t-1."""
    return rows[lagged_target_column].to_numpy()


def country_mean_prediction(training_rows: pd.DataFrame, rows: pd.DataFrame, target_column: str) -> np.ndarray:
    """Baseline B2: mean target of the country over the training rows.

    A country without training rows (possible in GroupKFold for single-region
    countries) gets the overall training mean.
    """
    country_means = training_rows.groupby("country")[target_column].mean()
    return rows["country"].map(country_means).fillna(training_rows[target_column].mean()).to_numpy()


# --------------------------------------------------------------------------- #
# Tuning and cross-validation
# --------------------------------------------------------------------------- #
def tune_on_validation(model_key: str, parameter_grid: dict, numeric_features: list[str],
                       categorical_features: list[str], training_rows: pd.DataFrame,
                       validation_rows: pd.DataFrame, target_column: str) -> tuple[dict, pd.DataFrame]:
    """Fit every grid point on the training rows and score it on the validation rows.

    Returns the parameters with the lowest validation RMSE and the full grid table.
    The test rows are never seen here.
    """
    feature_columns = numeric_features + categorical_features
    candidates = list(ParameterGrid(parameter_grid))
    grid_rows = []
    for parameters in candidates:
        pipeline = build_pipeline(model_key, numeric_features, categorical_features, parameters, for_tuning=True)
        pipeline.fit(training_rows[feature_columns], training_rows[target_column])
        predicted = pipeline.predict(validation_rows[feature_columns])
        grid_rows.append({**parameters, "validation_rmse": regression_metrics(validation_rows[target_column], predicted)["rmse"]})
    grid_table = pd.DataFrame(grid_rows)
    # The winning parameters are taken from the candidate list, not from the table, so
    # that integers stay integers (min_samples_leaf=1 must not become the fraction 1.0).
    best_parameters = candidates[int(grid_table["validation_rmse"].idxmin())]
    return best_parameters, grid_table


def tune_with_group_kfold(model_key: str, parameter_grid: dict, numeric_features: list[str],
                          categorical_features: list[str], training_rows: pd.DataFrame,
                          target_column: str, n_splits: int = 5) -> tuple[dict, pd.DataFrame]:
    """Choose parameters by GroupKFold (groups = region) inside the training rows.

    Used for every model in Stage 2, which has no separate validation year, and for the
    LASSO penalty in Stage 1. The score of a grid point is the RMSE of the pooled
    out-of-fold predictions.
    """
    candidates = list(ParameterGrid(parameter_grid))
    grid_rows = []
    for parameters in candidates:
        scores = group_kfold_metrics(model_key, parameters, numeric_features, categorical_features,
                                     training_rows, target_column, n_splits, for_tuning=True)
        grid_rows.append({**parameters, "cv_rmse": scores["rmse"]})
    grid_table = pd.DataFrame(grid_rows)
    return candidates[int(grid_table["cv_rmse"].idxmin())], grid_table


def group_kfold_predictions(model_key: str, parameters: dict, numeric_features: list[str],
                            categorical_features: list[str], rows: pd.DataFrame, target_column: str,
                            n_splits: int = 5, for_tuning: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold predictions with GroupKFold by region: every region is predicted by a
    model that never saw it. Returns (predictions, fold number of each row)."""
    feature_columns = numeric_features + categorical_features
    predictions = np.full(len(rows), np.nan)
    fold_of_row = np.zeros(len(rows), dtype=int)
    splitter = GroupKFold(n_splits=n_splits)
    for fold, (train_index, test_index) in enumerate(splitter.split(rows, groups=rows["geo"])):
        pipeline = build_pipeline(model_key, numeric_features, categorical_features, parameters, for_tuning)
        pipeline.fit(rows.iloc[train_index][feature_columns], rows.iloc[train_index][target_column])
        predictions[test_index] = pipeline.predict(rows.iloc[test_index][feature_columns])
        fold_of_row[test_index] = fold
    return predictions, fold_of_row


def regions_held_out_prediction(model_key: str, parameters: dict, numeric_features: list[str],
                                categorical_features: list[str], fit_rows: pd.DataFrame,
                                predict_rows: pd.DataFrame, target_column: str, n_splits: int = 5) -> np.ndarray:
    """Predict 'predict_rows' with models that have never seen the regions they predict.

    The regions of 'predict_rows' are divided into n_splits folds. For each fold a model is
    fitted on the 'fit_rows' of all other regions and predicts the fold's rows. Compared with
    fit_and_predict on the same rows, the one difference is that the model has not seen the
    region in earlier years, so it cannot recognise it by indicators that hardly change (its
    population, for example) and repeat its earlier rate.
    """
    predictions = np.full(len(predict_rows), np.nan)
    for _, fold_index in GroupKFold(n_splits=n_splits).split(predict_rows, groups=predict_rows["geo"]):
        fold_rows = predict_rows.iloc[fold_index]
        rows_of_other_regions = fit_rows[~fit_rows["geo"].isin(fold_rows["geo"])]
        _, predictions[fold_index] = fit_and_predict(model_key, parameters, numeric_features, categorical_features,
                                                     rows_of_other_regions, fold_rows, target_column)
    return predictions


def group_kfold_metrics(model_key: str, parameters: dict, numeric_features: list[str],
                        categorical_features: list[str], rows: pd.DataFrame, target_column: str,
                        n_splits: int = 5, for_tuning: bool = False) -> dict:
    """Pooled out-of-fold metrics of GroupKFold by region, plus the spread of fold RMSEs."""
    predictions, fold_of_row = group_kfold_predictions(
        model_key, parameters, numeric_features, categorical_features, rows, target_column, n_splits, for_tuning)
    return _fold_metrics(rows[target_column].to_numpy(), predictions, fold_of_row)


def baseline_group_kfold_metrics(rows: pd.DataFrame, target_column: str, lagged_target_column: str,
                                 n_splits: int = 5) -> dict[str, dict]:
    """GroupKFold metrics of the two baselines on the same folds as the models."""
    actual = rows[target_column].to_numpy()
    fold_of_row = np.zeros(len(rows), dtype=int)
    country_mean_predictions = np.full(len(rows), np.nan)
    for fold, (train_index, test_index) in enumerate(GroupKFold(n_splits=n_splits).split(rows, groups=rows["geo"])):
        country_mean_predictions[test_index] = country_mean_prediction(rows.iloc[train_index], rows.iloc[test_index], target_column)
        fold_of_row[test_index] = fold
    return {
        "persistence": _fold_metrics(actual, persistence_prediction(rows, lagged_target_column), fold_of_row),
        "country_mean": _fold_metrics(actual, country_mean_predictions, fold_of_row),
    }


def _fold_metrics(actual: np.ndarray, predicted: np.ndarray, fold_of_row: np.ndarray) -> dict:
    fold_rmses = [regression_metrics(actual[fold_of_row == fold], predicted[fold_of_row == fold])["rmse"]
                  for fold in np.unique(fold_of_row)]
    return {**regression_metrics(actual, predicted), "rmse_fold_sd": float(np.std(fold_rmses, ddof=1))}


# --------------------------------------------------------------------------- #
# Preferred model
# --------------------------------------------------------------------------- #
def select_preferred_model(test_rmse_by_model: dict[str, float], tie_tolerance: float) -> tuple[str, list[str]]:
    """Selection rule: lowest test RMSE, interpretability as the tiebreaker.

    Every model whose test RMSE is within 'tie_tolerance' percentage points of the
    best one counts as tied; among the tied models the most interpretable wins
    (order of MODEL_KEYS). Returns (preferred model key, list of tied model keys).
    """
    best_rmse = min(test_rmse_by_model.values())
    tied_models = [key for key in MODEL_KEYS if key in test_rmse_by_model
                   and test_rmse_by_model[key] - best_rmse <= tie_tolerance]
    return tied_models[0], tied_models
