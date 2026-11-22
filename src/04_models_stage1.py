"""Step 4: Stage 1 models. Predict the youth unemployment rate (15-29) of year t from
lag-1 structural indicators.

Reads
    data/processed/panel_stage1.csv

Design
    Sample          region-years with a published target AND a published lagged target, so
                    that the persistence baseline, the structural models and the
                    autoregressive models are compared on exactly the same rows.
    Temporal split  train = target years 2016-2022, validation = 2023 (hyperparameters),
                    test = 2024-2025. The test years are never used for tuning. After
                    tuning, each model is refitted on 2016-2023 and evaluated on the test.
    GroupKFold      5 folds by region on the training years: every region is predicted by
                    a model that never saw it (generalisation to new regions).
    Baselines       B1 persistence (value of t-1), B2 country mean of the training years.
    Models          OLS, LASSO, decision tree, random forest, gradient boosting.
    Specifications  structural      lag-1 digital, economic, demographic and education
                                    features + country + year + COVID flag (no lagged target)
                    autoregressive  structural + lagged youth unemployment rate
    Metrics         RMSE (primary), MAE, R squared. RMSE is primary because it is in
                    percentage points of the target and penalises large misses, which are
                    the costly ones for a funder (they occur in high-unemployment regions).

Writes (outputs/tables/, CSV and Markdown unless stated)
    tab_17_stage1_model_comparison        baselines and 5 models x 2 specifications
    tab_18_stage1_hyperparameters         tuned values and validation RMSE
    tab_19_stage1_ols_coefficients        OLS with heteroscedasticity-robust (HC3) errors
    tab_20_stage1_ols_vif                 variance inflation factors
    tab_21_stage1_lasso_coefficients      coefficients that survive the LASSO penalty
    tab_22_stage1_permutation_importance  on the test set, preferred model of each specification
    tab_23_stage1_error_direction         under- vs over-prediction, preferred model vs persistence
    tab_24_stage1_residuals_by_country    test residuals by country
    tab_25_stage1_residuals_by_gdp_tercile
    tab_26_stage1_ten_largest_errors      with region names and possible reasons
    tab_27_stage1_robustness              robustness checks (appendix)
    tab_28_stage1_test_predictions        test-set predictions of every model (input of the residual map)
    stage1_summary.json                   preferred models and headline numbers

Writes (outputs/figures/)
    fig_06_stage1_model_comparison, fig_07_stage1_ols_diagnostics, fig_08_stage1_decision_tree,
    fig_09_stage1_permutation_importance, fig_10_stage1_partial_dependence,
    fig_11_stage1_predicted_vs_actual, and their captions in captions.md

Run from the repository root:  python src/04_models_stage1.py   (about 5 minutes)
"""

from __future__ import annotations

import json
import textwrap

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.tree import plot_tree
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

from modelling import (
    MODEL_KEYS,
    MODEL_LABELS,
    STAGE1_PARAMETER_GRIDS,
    baseline_group_kfold_metrics,
    bootstrap_rmse_difference,
    build_pipeline,
    country_mean_prediction,
    group_kfold_metrics,
    persistence_prediction,
    regression_metrics,
    select_preferred_model,
    transformed_feature_names,
    tune_on_validation,
)
from utils import (
    COLOR_BLUE,
    COLOR_ORANGE,
    COLOR_TEXT,
    COLOR_TEXT_MUTED,
    COVID_TARGET_YEARS,
    FEATURE_GROUP,
    LAGGED_TARGET_COLUMN,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    ROBUSTNESS_LAGGED_TARGET_COLUMN,
    ROBUSTNESS_TARGET_COLUMN,
    STRUCTURAL_FEATURES,
    TABLES_DIR,
    TARGET_COLUMN,
    apply_plot_style,
    feature_label,
    print_section,
    save_figure,
    save_table,
    write_caption,
)

apply_plot_style()
import matplotlib.pyplot as plt  # noqa: E402  (imported after the backend is set)

# --------------------------------------------------------------------------- #
# Design constants
# --------------------------------------------------------------------------- #
TRAIN_YEARS = list(range(2016, 2023))      # target years 2016-2022
VALIDATION_YEAR = 2023
TEST_YEARS = [2024, 2025]
CATEGORICAL_FEATURES = ["country"]
SPECIFICATIONS = {
    "structural": STRUCTURAL_FEATURES + ["year", "covid_flag"],
    "autoregressive": STRUCTURAL_FEATURES + ["year", "covid_flag", LAGGED_TARGET_COLUMN],
}
# Two models whose test RMSE differ by less than this many percentage points count as
# tied; the more interpretable one is then preferred.
TIE_TOLERANCE = 0.05
PERMUTATION_REPEATS = 30
LARGE_ERROR_THRESHOLD = 3.0   # points; used when counting large under- and over-predictions

# Region attributes used to describe the largest errors (geographic facts, NUTS 2024 codes).
CAPITAL_REGIONS = {
    "AT13", "BE10", "BG41", "CY00", "CZ01", "DE30", "DK01", "EE00", "EL30", "ES30", "FI1B", "FR10",
    "HR05", "HU11", "IE06", "ITI4", "LT01", "LU00", "LV00", "MT00", "NL32", "PL91", "PT1A", "RO32",
    "SE11", "SI04", "SK01",
}
ISLAND_OR_OUTERMOST_REGIONS = {
    "CY00", "MT00", "EL41", "EL42", "EL43", "EL62", "ES53", "ES63", "ES64", "ES70", "FI20", "FRM0",
    "FRY1", "FRY2", "FRY3", "FRY4", "FRY5", "ITG1", "ITG2", "PT20", "PT30",
}


def in_sentence(label: str) -> str:
    """Lower-case the first letter of a label for use inside a sentence (acronyms stay)."""
    return label if label.split()[0].isupper() else label[0].lower() + label[1:]


def join_names(names: list[str]) -> str:
    """'A, B and C' from a list of names."""
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# --------------------------------------------------------------------------- #
# Fitting and evaluating the models
# --------------------------------------------------------------------------- #
def fit_and_evaluate(rows: dict, specification: str, numeric_features: list[str]) -> dict:
    """Tune, cross-validate, refit and test the five models of one specification.

    'rows' holds the row subsets 'train', 'validation', 'train_validation' and 'test'.
    Returns a dict per model: tuned parameters, grid size, validation / GroupKFold /
    test metrics, test predictions and the fitted final pipeline.
    """
    feature_columns = numeric_features + CATEGORICAL_FEATURES
    results = {}
    for model_key in MODEL_KEYS:
        parameters, grid_table = tune_on_validation(
            model_key, STAGE1_PARAMETER_GRIDS[model_key], numeric_features, CATEGORICAL_FEATURES,
            rows["train"], rows["validation"], TARGET_COLUMN)
        cross_validation = group_kfold_metrics(
            model_key, parameters, numeric_features, CATEGORICAL_FEATURES, rows["train"], TARGET_COLUMN)

        # Final model: tuned parameters, refitted on training + validation years.
        final_pipeline = build_pipeline(model_key, numeric_features, CATEGORICAL_FEATURES, parameters)
        final_pipeline.fit(rows["train_validation"][feature_columns], rows["train_validation"][TARGET_COLUMN])
        test_prediction = final_pipeline.predict(rows["test"][feature_columns])
        test_metrics = regression_metrics(rows["test"][TARGET_COLUMN], test_prediction)
        test_by_year = {
            year: regression_metrics(rows["test"].loc[rows["test"]["year"] == year, TARGET_COLUMN],
                                     test_prediction[(rows["test"]["year"] == year).to_numpy()])["rmse"]
            for year in TEST_YEARS
        }
        results[model_key] = {
            "parameters": parameters, "grid_points": len(grid_table),
            "validation_rmse": float(grid_table["validation_rmse"].min()),
            "group_kfold": cross_validation, "test": test_metrics, "test_rmse_by_year": test_by_year,
            "test_prediction": test_prediction, "pipeline": final_pipeline,
        }
        print(f"  {specification:14s} {MODEL_LABELS[model_key]:24s} validation RMSE {results[model_key]['validation_rmse']:.3f} | "
              f"GroupKFold RMSE {cross_validation['rmse']:.3f} | test RMSE {test_metrics['rmse']:.3f}  "
              f"MAE {test_metrics['mae']:.3f}  R2 {test_metrics['r2']:.3f} | {parameters}")
    return results


def evaluate_baselines(rows: dict) -> dict:
    """Validation, GroupKFold and test metrics of the two baselines."""
    test, validation = rows["test"], rows["validation"]
    predictions = {
        "persistence": {"validation": persistence_prediction(validation, LAGGED_TARGET_COLUMN),
                        "test": persistence_prediction(test, LAGGED_TARGET_COLUMN)},
        # Country means come from the same years the models are fitted on.
        "country_mean": {"validation": country_mean_prediction(rows["train"], validation, TARGET_COLUMN),
                         "test": country_mean_prediction(rows["train_validation"], test, TARGET_COLUMN)},
    }
    cross_validation = baseline_group_kfold_metrics(rows["train"], TARGET_COLUMN, LAGGED_TARGET_COLUMN)
    baselines = {}
    for key, prediction in predictions.items():
        baselines[key] = {
            "validation_rmse": regression_metrics(validation[TARGET_COLUMN], prediction["validation"])["rmse"],
            "group_kfold": cross_validation[key],
            "test": regression_metrics(test[TARGET_COLUMN], prediction["test"]),
            "test_rmse_by_year": {
                year: regression_metrics(test.loc[test["year"] == year, TARGET_COLUMN],
                                         prediction["test"][(test["year"] == year).to_numpy()])["rmse"]
                for year in TEST_YEARS},
            "test_prediction": prediction["test"],
        }
        print(f"  {MODEL_LABELS[key]:40s} validation RMSE {baselines[key]['validation_rmse']:.3f} | "
              f"GroupKFold RMSE {cross_validation[key]['rmse']:.3f} | test RMSE {baselines[key]['test']['rmse']:.3f}  "
              f"MAE {baselines[key]['test']['mae']:.3f}  R2 {baselines[key]['test']['r2']:.3f}")
    return baselines


def comparison_table(baselines: dict, results: dict, test_rows: pd.DataFrame) -> pd.DataFrame:
    """One row per baseline and per model x specification."""
    actual, regions = test_rows[TARGET_COLUMN].to_numpy(), test_rows["geo"].to_numpy()
    persistence_test_prediction = baselines["persistence"]["test_prediction"]

    def as_row(specification: str, key: str, entry: dict) -> dict:
        # Is the model reliably better than persistence on the test set? (bootstrap over regions)
        interval_low, interval_high = ((0.0, 0.0) if key == "persistence" else bootstrap_rmse_difference(
            actual, entry["test_prediction"], persistence_test_prediction, regions))
        return {
            "rmse_minus_persistence": entry["test"]["rmse"] - baselines["persistence"]["test"]["rmse"],
            "rmse_minus_persistence_ci95_low": interval_low, "rmse_minus_persistence_ci95_high": interval_high,
            "specification": specification, "model": MODEL_LABELS[key],
            "validation_rmse_2023": entry["validation_rmse"],
            "test_rmse": entry["test"]["rmse"], "test_mae": entry["test"]["mae"], "test_r2": entry["test"]["r2"],
            "test_rmse_2024": entry["test_rmse_by_year"][2024], "test_rmse_2025": entry["test_rmse_by_year"][2025],
            "group_kfold_rmse": entry["group_kfold"]["rmse"], "group_kfold_rmse_fold_sd": entry["group_kfold"]["rmse_fold_sd"],
            "group_kfold_mae": entry["group_kfold"]["mae"], "group_kfold_r2": entry["group_kfold"]["r2"],
        }
    table_rows = [as_row("baseline", key, entry) for key, entry in baselines.items()]
    for specification, models in results.items():
        table_rows += [as_row(specification, key, models[key]) for key in MODEL_KEYS]
    table = pd.DataFrame(table_rows)
    persistence_rmse = baselines["persistence"]["test"]["rmse"]
    table["test_rmse_vs_persistence_pct"] = 100 * (table["test_rmse"] / persistence_rmse - 1)
    table["reliably_better_than_persistence"] = np.where(table["rmse_minus_persistence_ci95_high"] < 0, "yes", "no")
    # Put the identifying columns and the headline metrics first.
    leading = ["specification", "model", "validation_rmse_2023", "test_rmse", "test_mae", "test_r2"]
    return table[leading + [column for column in table.columns if column not in leading]]


# --------------------------------------------------------------------------- #
# Interpretation of the linear models
# --------------------------------------------------------------------------- #
def ols_design_matrix(rows: pd.DataFrame, numeric_features: list[str], countries: list[str]) -> pd.DataFrame:
    """Design matrix for statsmodels: unstandardised features, country dummies, constant."""
    country_dummies = pd.get_dummies(
        pd.Categorical(rows["country"], categories=countries), prefix="country", drop_first=True, dtype=float)
    country_dummies.index = rows.index
    return sm.add_constant(pd.concat([rows[numeric_features].astype(float), country_dummies], axis=1), has_constant="add")


def interpret_ols(rows: dict, results: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """statsmodels OLS on the final-fit rows (2016-2023) for both specifications.

    Returns the coefficient table (robust HC3 errors), the VIF table and, for the
    structural specification, the fitted values / residuals and test statistics.
    """
    fit_rows = rows["train_validation"]
    countries = sorted(fit_rows["country"].unique())
    coefficient_parts, vif_parts, diagnostics = [], [], {}
    for specification, numeric_features in SPECIFICATIONS.items():
        design = ols_design_matrix(fit_rows, numeric_features, countries)
        target = fit_rows[TARGET_COLUMN]
        plain_fit = sm.OLS(target, design).fit()
        robust_fit = plain_fit.get_robustcov_results(cov_type="HC3")

        # The statsmodels fit is the same model as the scikit-learn OLS pipeline: check it.
        test_design = ols_design_matrix(rows["test"], numeric_features, countries)
        assert np.allclose(plain_fit.predict(test_design), results[specification]["ols"]["test_prediction"], atol=1e-6)

        breusch_pagan_statistic, breusch_pagan_p, _, _ = het_breuschpagan(plain_fit.resid, design)
        confidence = robust_fit.conf_int()
        table = pd.DataFrame({
            "specification": specification, "term": design.columns,
            "coefficient": robust_fit.params, "robust_se": robust_fit.bse, "t": robust_fit.tvalues,
            "p_value": robust_fit.pvalues, "ci_low": confidence[:, 0], "ci_high": confidence[:, 1],
        })
        table = table[~table["term"].str.startswith("country_")].copy()
        table["label"] = table["term"].map(lambda term: "Constant" if term == "const" else feature_label(term))
        # Effect of a one-standard-deviation change of the feature, in points of the target.
        table["effect_of_1sd"] = [np.nan if term == "const" else coefficient * fit_rows[term].std()
                                  for term, coefficient in zip(table["term"], table["coefficient"])]
        table["n"] = int(plain_fit.nobs)
        table["r2"] = plain_fit.rsquared
        table["adj_r2"] = plain_fit.rsquared_adj
        table["breusch_pagan_p"] = breusch_pagan_p
        coefficient_parts.append(table)

        # VIF of each numeric feature: (a) among the numeric features, (b) in the full
        # design, i.e. also given the country dummies.
        numeric_design = sm.add_constant(fit_rows[numeric_features].astype(float))
        vif_parts.append(pd.DataFrame({
            "specification": specification, "feature": numeric_features,
            "label": [feature_label(feature) for feature in numeric_features],
            "vif_numeric_features": [variance_inflation_factor(numeric_design.to_numpy(), index + 1)
                                     for index in range(len(numeric_features))],
            "vif_with_country_dummies": [variance_inflation_factor(design.to_numpy(), design.columns.get_loc(feature))
                                         for feature in numeric_features],
        }))
        diagnostics[specification] = {
            "fitted": plain_fit.fittedvalues.to_numpy(), "residuals": plain_fit.resid.to_numpy(),
            "breusch_pagan_statistic": float(breusch_pagan_statistic), "breusch_pagan_p": float(breusch_pagan_p),
            "r2": float(plain_fit.rsquared), "adj_r2": float(plain_fit.rsquared_adj), "n": int(plain_fit.nobs),
            "n_country_dummies": int(sum(column.startswith("country_") for column in design.columns)),
        }
        print(f"  OLS {specification}: n = {int(plain_fit.nobs)}, R2 = {plain_fit.rsquared:.3f}, adj. R2 = "
              f"{plain_fit.rsquared_adj:.3f}, Breusch-Pagan LM = {breusch_pagan_statistic:.1f} (p = {breusch_pagan_p:.2g})")
    return pd.concat(coefficient_parts, ignore_index=True), pd.concat(vif_parts, ignore_index=True), diagnostics


def lasso_coefficients(results: dict) -> pd.DataFrame:
    """Coefficients of the tuned LASSO (features standardised, so sizes are comparable)."""
    parts = []
    for specification, models in results.items():
        pipeline = models["lasso"]["pipeline"]
        names = transformed_feature_names(pipeline)
        coefficients = pipeline.named_steps["model"].coef_
        table = pd.DataFrame({"specification": specification, "term": names, "standardised_coefficient": coefficients})
        table["label"] = table["term"].map(feature_label)
        table["survives"] = np.where(table["standardised_coefficient"] != 0, "yes", "no")
        table["alpha"] = models["lasso"]["parameters"]["alpha"]
        parts.append(table)
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- #
# Error analysis
# --------------------------------------------------------------------------- #
def error_direction_row(label: str, actual: np.ndarray, predicted: np.ndarray, high_need_threshold: float) -> dict:
    """Both error directions. residual = actual - predicted, so a positive residual is an
    UNDER-prediction (the region is worse off than predicted and could miss funding)."""
    residual = actual - predicted
    under, over = residual[residual > 0], residual[residual < 0]
    is_high_need, flagged = actual >= high_need_threshold, predicted >= high_need_threshold
    return {
        "model": label, "n": len(residual), "mean_error_bias": residual.mean(),
        "under_predicted_n": len(under), "under_predicted_pct": 100 * len(under) / len(residual),
        "mean_under_prediction": under.mean() if len(under) else 0.0,
        "under_by_more_than_3_points": int((residual > LARGE_ERROR_THRESHOLD).sum()),
        "largest_under_prediction": residual.max(),
        "over_predicted_n": len(over), "over_predicted_pct": 100 * len(over) / len(residual),
        "mean_over_prediction": -over.mean() if len(over) else 0.0,
        "over_by_more_than_3_points": int((residual < -LARGE_ERROR_THRESHOLD).sum()),
        "largest_over_prediction": -residual.min(),
        "rmse_high_need_regions": float(np.sqrt(np.mean(residual[is_high_need] ** 2))),
        "rmse_other_regions": float(np.sqrt(np.mean(residual[~is_high_need] ** 2))),
        "high_need_region_years": int(is_high_need.sum()),
        "high_need_correctly_flagged": int((is_high_need & flagged).sum()),
        "high_need_missed": int((is_high_need & ~flagged).sum()),
        "false_alarms": int((~is_high_need & flagged).sum()),
    }


def describe_largest_errors(test_rows: pd.DataFrame, panel: pd.DataFrame, how_many: int = 10) -> pd.DataFrame:
    """The largest absolute test errors with attributes that may explain them.

    The 'possible reasons' are facts about the observation taken from the data (reliability
    flag, series break, size of the year-on-year change, imputed features, small population)
    or about the region (capital, island or outermost region). They are candidates, not
    proven causes.
    """
    flag_lookup = panel.set_index(["geo", "year"])["target_low_reliability"]
    largest = test_rows.reindex(test_rows["residual"].abs().sort_values(ascending=False).index).head(how_many)
    described = []
    for row in largest.itertuples():
        change = getattr(row, TARGET_COLUMN) - getattr(row, LAGGED_TARGET_COLUMN)
        population = np.exp(row.log_population_total_lag1)
        reasons = []
        if row.target_low_reliability == 1:
            reasons.append("target flagged low reliability (u)")
        if flag_lookup.get((row.geo, row.year - 1), 0) == 1:
            reasons.append("previous year's value flagged low reliability")
        if row.target_series_break == 1:
            reasons.append("break in series (b)")
        if abs(change) >= LARGE_ERROR_THRESHOLD:
            reasons.append(f"rate moved {change:+.1f} points in one year")
        if row.geo in ISLAND_OR_OUTERMOST_REGIONS:
            reasons.append("island or outermost region")
        if row.geo in CAPITAL_REGIONS:
            reasons.append("capital region")
        if population < 500_000:
            reasons.append(f"small population ({population / 1000:.0f} thousand)")
        if row.n_features_imputed > 0:
            reasons.append(f"{row.n_features_imputed} imputed feature(s)")
        described.append({
            "geo": row.geo, "region": row.region_name, "country": row.country, "year": row.year,
            "actual": getattr(row, TARGET_COLUMN), "predicted": row.predicted, "residual": row.residual,
            "direction": "under-predicted" if row.residual > 0 else "over-predicted",
            "previous_year": getattr(row, LAGGED_TARGET_COLUMN),
            "possible_reasons": "; ".join(reasons) if reasons else "none of the checked attributes applies",
        })
    return pd.DataFrame(described)


# --------------------------------------------------------------------------- #
# Robustness checks
# --------------------------------------------------------------------------- #
def robustness_checks(panel: pd.DataFrame, results: dict, preferred_by_specification: dict) -> pd.DataFrame:
    """One table: each check re-runs the preferred model of each specification with the
    hyperparameters of the main run (no re-tuning) on training years 2016-2023 and tests
    on 2024-2025."""
    def run(variant: str, specification: str, model_key: str, rows: pd.DataFrame, numeric_features: list[str],
            target_column: str = TARGET_COLUMN, lagged_target_column: str = LAGGED_TARGET_COLUMN,
            training_filter=None) -> dict:
        usable = rows.dropna(subset=[target_column, lagged_target_column])
        training = usable[usable["year"] < TEST_YEARS[0]]
        if training_filter is not None:
            training = training[training_filter(training)]
        test = usable[usable["year"].isin(TEST_YEARS)]
        feature_columns = numeric_features + CATEGORICAL_FEATURES
        pipeline = build_pipeline(model_key, numeric_features, CATEGORICAL_FEATURES,
                                  results[specification][model_key]["parameters"])
        pipeline.fit(training[feature_columns], training[target_column])
        metrics = regression_metrics(test[target_column], pipeline.predict(test[feature_columns]))
        persistence = regression_metrics(test[target_column], test[lagged_target_column])
        return {"check": variant, "specification": specification, "model": MODEL_LABELS[model_key],
                "n_train": len(training), "n_test": len(test), "test_rmse": metrics["rmse"],
                "test_mae": metrics["mae"], "test_r2": metrics["r2"],
                "persistence_rmse_same_rows": persistence["rmse"]}

    # Pre-imputation version of the panel: imputed cells set back to missing.
    panel_with_gaps = panel.copy()
    imputed_lists = panel_with_gaps["imputed_features"].fillna("").str.split(";")
    for feature in STRUCTURAL_FEATURES:
        panel_with_gaps.loc[imputed_lists.map(lambda names: feature in names), feature] = np.nan

    check_rows = []
    for specification, numeric_features in SPECIFICATIONS.items():
        model_key = preferred_by_specification[specification]
        check_rows.append(run("main run", specification, model_key, panel, numeric_features))

        # (1) target 15-24 instead of 15-29; the autoregressive lag is then the 15-24 lag.
        features_15_24 = [ROBUSTNESS_LAGGED_TARGET_COLUMN if f == LAGGED_TARGET_COLUMN else f for f in numeric_features]
        check_rows.append(run("target 15-24 instead of 15-29", specification, model_key, panel, features_15_24,
                              target_column=ROBUSTNESS_TARGET_COLUMN, lagged_target_column=ROBUSTNESS_LAGGED_TARGET_COLUMN))
        # (2) without low-reliability target values (training and test).
        check_rows.append(run("drop low-reliability (u) rows", specification, model_key,
                              panel[panel["target_low_reliability"] == 0], numeric_features))
        # (3) without the COVID target years in training.
        check_rows.append(run("drop COVID target years 2020-2021 from training", specification, model_key, panel,
                              numeric_features, training_filter=lambda rows: ~rows["year"].isin(COVID_TARGET_YEARS)))
        # (4) gradient boosting on imputed features vs on features with native missing values.
        check_rows.append(run("gradient boosting, imputed features", specification, "gradient_boosting", panel, numeric_features))
        check_rows.append(run("gradient boosting, native missing values (no imputation)", specification,
                              "gradient_boosting", panel_with_gaps, numeric_features))
        # (5) ablation: the structural specification without the lagged total unemployment rate.
        if specification == "structural":
            without_total_unemployment = [f for f in numeric_features if f != "unemp_rate_15_74_lag1"]
            check_rows.append(run("without lagged total unemployment rate 15-74", specification, model_key, panel,
                                  without_total_unemployment))
    table = pd.DataFrame(check_rows)
    main_rmse = table[table["check"] == "main run"].set_index("specification")["test_rmse"]
    table["rmse_change_vs_main"] = table["test_rmse"] - table["specification"].map(main_rmse)
    table["rmse_vs_persistence_pct"] = 100 * (table["test_rmse"] / table["persistence_rmse_same_rows"] - 1)
    return table


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def figure_model_comparison(comparison: pd.DataFrame, baselines: dict, preferred: dict) -> None:
    """fig_06: test RMSE of the five models in both specifications, with the baselines."""
    models = [MODEL_LABELS[key] for key in MODEL_KEYS]
    figure, axis = plt.subplots(figsize=(8.6, 4.4))
    bar_height = 0.36
    for offset, (specification, color) in enumerate((("structural", COLOR_BLUE), ("autoregressive", COLOR_ORANGE))):
        rmse = comparison[comparison["specification"] == specification].set_index("model")["test_rmse"].reindex(models)
        positions = np.arange(len(models)) + (offset - 0.5) * (bar_height + 0.04)
        axis.barh(positions, rmse, height=bar_height, color=color, label=f"{specification} specification")
        for position, value in zip(positions, rmse):
            # White backing so the baseline line never runs through a number.
            axis.text(value + 0.03, position, f"{value:.2f}", va="center", fontsize=8, color=COLOR_TEXT, zorder=5,
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})
    persistence_rmse = baselines["persistence"]["test"]["rmse"]
    country_mean_rmse = baselines["country_mean"]["test"]["rmse"]
    axis.axvline(persistence_rmse, color=COLOR_TEXT, linewidth=1.2, zorder=3)
    axis.text(persistence_rmse + 0.04, -0.62, f"persistence baseline {persistence_rmse:.2f}", fontsize=8.5,
              color=COLOR_TEXT, va="center", ha="left")
    axis.set_yticks(range(len(models)))
    axis.set_yticklabels(models)
    axis.invert_yaxis()
    axis.set_ylim(len(models) - 0.4, -0.75)
    axis.set_xlim(0, max(comparison.loc[comparison["specification"] != "baseline", "test_rmse"].max(), persistence_rmse) * 1.22)
    axis.set_xlabel(f"Test RMSE, percentage points (target years {TEST_YEARS[0]}-{TEST_YEARS[-1]}); lower is better")
    axis.set_title("Stage 1: test error of the five models against the persistence baseline")
    axis.grid(axis="y", visible=False)
    axis.legend(loc="lower right")
    save_figure(figure, "fig_06_stage1_model_comparison")

    structural = comparison[comparison["specification"] == "structural"].set_index("model")
    autoregressive = comparison[comparison["specification"] == "autoregressive"].set_index("model")
    best_structural, best_autoregressive = structural["test_rmse"].idxmin(), autoregressive["test_rmse"].idxmin()
    beating = int((comparison.loc[comparison["specification"] != "baseline", "test_rmse"] < persistence_rmse).sum())
    reliably_better = int(((comparison["specification"] != "baseline")
                           & (comparison["reliably_better_than_persistence"] == "yes")).sum())

    def versus_persistence(rmse: float) -> str:
        change = 100 * (rmse / persistence_rmse - 1)
        return f"{abs(change):.1f}% {'below' if change < 0 else 'above'} persistence"

    write_caption(
        "fig_06_stage1_model_comparison",
        "Stage 1 model comparison on the test years 2024-2025",
        f"""Bars show the test RMSE of each model after refitting on target years 2016-2023; the vertical line is
        the persistence baseline (last year's value, RMSE {persistence_rmse:.2f} points). The country-mean
        baseline is far worse (RMSE {country_mean_rmse:.2f}) and is not drawn. {beating} of the 10 model and
        specification combinations have a lower test RMSE than persistence; for {reliably_better} of them the
        95% bootstrap interval of the difference (regions resampled) lies entirely below zero. In the structural specification the
        best model is {in_sentence(best_structural)} with an RMSE of {structural.loc[best_structural, 'test_rmse']:.2f}
        ({versus_persistence(structural.loc[best_structural, 'test_rmse'])}); in the autoregressive specification
        it is {in_sentence(best_autoregressive)} with {autoregressive.loc[best_autoregressive, 'test_rmse']:.2f}
        ({versus_persistence(autoregressive.loc[best_autoregressive, 'test_rmse'])}). Adding the lagged target
        changes the RMSE of the best model by
        {autoregressive['test_rmse'].min() - structural['test_rmse'].min():+.2f} points.
        {preferred['selection_sentence']}""",
    )


def figure_ols_diagnostics(diagnostics: dict) -> None:
    """fig_07: residuals vs fitted values and normal Q-Q plot of the structural OLS."""
    structural = diagnostics["structural"]
    figure, (axis_residuals, axis_qq) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axis_residuals.scatter(structural["fitted"], structural["residuals"], s=9, color=COLOR_BLUE, alpha=0.45, edgecolor="none")
    axis_residuals.axhline(0, color=COLOR_TEXT, linewidth=1)
    axis_residuals.set_xlabel("Fitted youth unemployment rate (%)")
    axis_residuals.set_ylabel("Residual (actual - fitted, points)")
    axis_residuals.set_title("Residuals vs fitted values")

    (theoretical_quantiles, ordered_residuals), (slope, intercept, _) = stats.probplot(structural["residuals"], dist="norm")
    axis_qq.scatter(theoretical_quantiles, ordered_residuals, s=9, color=COLOR_BLUE, alpha=0.45, edgecolor="none")
    axis_qq.plot(theoretical_quantiles, intercept + slope * theoretical_quantiles, color=COLOR_TEXT, linewidth=1)
    axis_qq.set_xlabel("Theoretical normal quantiles")
    axis_qq.set_ylabel("Ordered residuals (points)")
    axis_qq.set_title("Normal Q-Q plot")
    figure.tight_layout()
    save_figure(figure, "fig_07_stage1_ols_diagnostics")

    residuals, fitted = structural["residuals"], structural["fitted"]
    upper_half = fitted >= np.median(fitted)
    heteroscedastic = structural["breusch_pagan_p"] < 0.05
    write_caption(
        "fig_07_stage1_ols_diagnostics",
        "Diagnostics of the structural linear regression (fitted on target years 2016-2023)",
        f"""The structural OLS explains {100 * structural['r2']:.1f}% of the variance in the fitting sample
        (n = {structural['n']:,}, {structural['n_country_dummies']} country dummies). The spread of the residuals is
        {residuals[upper_half].std():.2f} points for the upper half of the fitted values against
        {residuals[~upper_half].std():.2f} for the lower half, and the Breusch-Pagan test
        {'rejects' if heteroscedastic else 'does not reject'} constant variance (LM =
        {structural['breusch_pagan_statistic']:.1f}, p = {structural['breusch_pagan_p']:.2g}).
        {'Standard errors in tab_19 are therefore heteroscedasticity-robust (HC3).' if heteroscedastic else 'Robust (HC3) standard errors are reported in tab_19 in any case.'}
        The residuals have skewness {stats.skew(residuals):.2f} and excess kurtosis {stats.kurtosis(residuals):.2f};
        the Q-Q plot shows how far the tails depart from the normal line. Predictions do not depend on normal
        residuals, but the p-values of individual coefficients should be read with this in mind.""",
    )


def figure_decision_tree(results: dict) -> None:
    """fig_08: the tuned decision tree of the structural specification."""
    pipeline = results["structural"]["decision_tree"]["pipeline"]
    tree = pipeline.named_steps["model"]
    labels = ["\n".join(textwrap.wrap(feature_label(name), 26)) for name in transformed_feature_names(pipeline)]
    depth_shown = min(tree.get_depth(), 3)
    figure, axis = plt.subplots(figsize=(13, 6.2))
    plot_tree(tree, feature_names=labels, max_depth=depth_shown, filled=True, rounded=True, impurity=False,
              precision=1, fontsize=8, ax=axis)
    axis.set_title(f"Tuned decision tree, structural specification (depth {tree.get_depth()}, "
                   f"{tree.get_n_leaves()} leaves; {'full tree' if depth_shown == tree.get_depth() else f'top {depth_shown} levels'} shown)\n"
                   "'value' is the predicted youth unemployment rate in %, 'samples' the number of training region-years")
    axis.grid(False)
    save_figure(figure, "fig_08_stage1_decision_tree")

    names = transformed_feature_names(pipeline)
    root_feature = names[tree.tree_.feature[0]]
    used_features = sorted({names[index] for index in tree.tree_.feature if index >= 0})
    parameters = results["structural"]["decision_tree"]["parameters"]
    write_caption(
        "fig_08_stage1_decision_tree",
        "Pruned decision tree of the structural specification",
        f"""Tuning on the 2023 validation year selected a maximum depth of {parameters['max_depth']} and at least
        {parameters['min_samples_leaf']} region-years per leaf, which gives a tree with {tree.get_n_leaves()} leaves.
        The first split is on {in_sentence(feature_label(root_feature))} at {tree.tree_.threshold[0]:.1f}, and the
        whole tree uses {len(used_features)} of the {len(names)} available features
        ({join_names([in_sentence(feature_label(name)) for name in used_features])}). The tree is the easiest
        model to explain to a policymaker, but its test RMSE of
        {results['structural']['decision_tree']['test']['rmse']:.2f} points should be compared with the other models
        in fig_06 before it is used.""",
    )


def figure_permutation_importance(importance: pd.DataFrame, preferred_by_specification: dict) -> None:
    """fig_09: permutation importance on the test set, preferred model of each specification."""
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for axis, (specification, color) in zip(axes, (("structural", COLOR_BLUE), ("autoregressive", COLOR_ORANGE))):
        top = importance[importance["specification"] == specification].head(12).iloc[::-1]
        axis.barh(top["label"], top["rmse_increase"], xerr=top["rmse_increase_sd"], color=color, height=0.62,
                  error_kw={"ecolor": COLOR_TEXT_MUTED, "elinewidth": 0.9})
        axis.axvline(0, color=COLOR_TEXT_MUTED, linewidth=0.8)
        axis.set_title(f"{specification.capitalize()} specification\n{MODEL_LABELS[preferred_by_specification[specification]]}")
        axis.set_xlabel("Increase in test RMSE when the feature is shuffled (points)")
        axis.grid(axis="y", visible=False)
    figure.tight_layout()
    save_figure(figure, "fig_09_stage1_permutation_importance")

    structural = importance[importance["specification"] == "structural"]
    autoregressive = importance[importance["specification"] == "autoregressive"]
    digital = structural[structural["group"] == "digital"]
    best_digital = digital.iloc[0]
    write_caption(
        "fig_09_stage1_permutation_importance",
        "Permutation importance on the test set (2024-2025)",
        f"""Each bar shows how much the test RMSE rises when one feature is shuffled across regions
        ({PERMUTATION_REPEATS} repetitions, lines show one standard deviation). In the structural specification
        ({in_sentence(MODEL_LABELS[preferred_by_specification['structural']])}) the most important features are
        {join_names([f"{in_sentence(row.label)} (+{row.rmse_increase:.2f})" for row in structural.head(3).itertuples()])}.
        The most important digital-adoption feature is {in_sentence(best_digital['label'])}, ranked
        {int(best_digital['rank'])} of {len(structural)} with an RMSE increase of {best_digital['rmse_increase']:.2f}
        points; the six digital features together account for
        {100 * digital['rmse_increase'].clip(lower=0).sum() / structural['rmse_increase'].clip(lower=0).sum():.1f}% of
        the summed importance. In the autoregressive specification
        ({in_sentence(MODEL_LABELS[preferred_by_specification['autoregressive']])}) the leading features are
        {join_names([f"{in_sentence(row.label)} (+{row.rmse_increase:.2f})" for row in autoregressive.head(3).itertuples()])}.
        Correlated features share importance, so a low bar does not prove that a feature is irrelevant, and
        importance is not a causal effect.""",
    )


def figure_partial_dependence(rows: dict, results: dict, preferred_by_specification: dict) -> None:
    """fig_10: partial dependence of the prediction on GDP per inhabitant and tertiary attainment."""
    fit_rows = rows["train_validation"]
    panels = [("log_gdp_pps_per_inhabitant_lag1", "GDP per inhabitant in t-1 (PPS, log scale)", True),
              ("tertiary_attainment_25_64_lag1", "Tertiary attainment 25-64 in t-1 (%)", False)]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    ranges = {}
    for axis, (feature, axis_label, is_log) in zip(axes, panels):
        for specification, color in (("structural", COLOR_BLUE), ("autoregressive", COLOR_ORANGE)):
            model_key = preferred_by_specification[specification]
            feature_columns = SPECIFICATIONS[specification] + CATEGORICAL_FEATURES
            dependence = partial_dependence(results[specification][model_key]["pipeline"], fit_rows[feature_columns],
                                            features=[feature], kind="average", grid_resolution=40)
            grid = np.exp(dependence["grid_values"][0]) if is_log else dependence["grid_values"][0]
            axis.plot(grid, dependence["average"][0], color=color, linewidth=2,
                      label=f"{specification}: {MODEL_LABELS[model_key]}")
            ranges[(feature, specification)] = (dependence["average"][0].max() - dependence["average"][0].min(),
                                                dependence["average"][0][-1] - dependence["average"][0][0])
        # Deciles of the feature as a rug along the bottom edge (x in data units, y in axis units).
        deciles = np.quantile(fit_rows[feature], np.arange(0.1, 1.0, 0.1))
        axis.plot(np.exp(deciles) if is_log else deciles, np.full(9, 0.03), "|", color=COLOR_TEXT_MUTED, markersize=9,
                  transform=axis.get_xaxis_transform())
        if is_log:
            axis.set_xscale("log")
            axis.set_xticks([15000, 20000, 30000, 40000, 50000])
            axis.set_xticklabels(["15,000", "20,000", "30,000", "40,000", "50,000"])
            axis.minorticks_off()
        axis.set_xlabel(axis_label)
    axes[0].set_ylabel("Average predicted youth unemployment rate (%)")
    axes[0].set_title("GDP per inhabitant")
    axes[1].set_title("Tertiary attainment")
    axes[1].legend(loc="best")
    figure.tight_layout()
    save_figure(figure, "fig_10_stage1_partial_dependence")

    def describe(feature: str, specification: str) -> str:
        spread, end_minus_start = ranges[(feature, specification)]
        direction = "lower" if end_minus_start < 0 else "higher"
        return f"{spread:.2f} points ({direction} at the high end of the range)"

    write_caption(
        "fig_10_stage1_partial_dependence",
        "Partial dependence of the prediction on GDP per inhabitant and tertiary attainment",
        f"""Each line shows the average prediction when one feature is varied over its 5th to 95th percentile and
        all other features keep their observed values (ticks on the horizontal axis mark the deciles). In the
        structural model the average prediction varies by {describe('log_gdp_pps_per_inhabitant_lag1', 'structural')}
        across the GDP range and by {describe('tertiary_attainment_25_64_lag1', 'structural')} across the range of
        tertiary attainment. In the autoregressive model the corresponding ranges are
        {describe('log_gdp_pps_per_inhabitant_lag1', 'autoregressive')} and
        {describe('tertiary_attainment_25_64_lag1', 'autoregressive')}. These are the model's average responses
        with correlated features held fixed, so they describe how the model uses each variable; they are not
        estimates of what would happen if a region's GDP or education level changed.""",
    )


def figure_predicted_vs_actual(test_rows: pd.DataFrame, preferred: dict, largest_errors: pd.DataFrame) -> None:
    """fig_11: predicted vs actual on the test set for the preferred model."""
    figure, axis = plt.subplots(figsize=(6.4, 6.0))
    upper = max(test_rows[TARGET_COLUMN].max(), test_rows["predicted"].max()) * 1.05
    axis.plot([0, upper], [0, upper], color=COLOR_TEXT, linewidth=1)
    axis.scatter(test_rows["predicted"], test_rows[TARGET_COLUMN], s=16, color=COLOR_BLUE, alpha=0.55, edgecolor="white", linewidth=0.4)
    for index, row in enumerate(largest_errors.head(5).itertuples()):
        # Alternate the label a little above and below the point so neighbours do not overlap.
        axis.annotate(f"{row.geo} {row.year}", (row.predicted, row.actual), xytext=(5, 5 if index % 2 == 0 else -5),
                      textcoords="offset points", fontsize=7.5, color=COLOR_TEXT_MUTED, va="center")
    axis.text(upper * 0.04, upper * 0.95, "above the line: under-predicted\n(region worse off than predicted)", fontsize=8,
              color=COLOR_TEXT_MUTED, va="top")
    axis.text(upper * 0.96, upper * 0.05, "below the line: over-predicted", fontsize=8, color=COLOR_TEXT_MUTED, ha="right")
    axis.set_xlim(0, upper)
    axis.set_ylim(0, upper)
    axis.set_xlabel("Predicted youth unemployment rate (%)")
    axis.set_ylabel("Actual youth unemployment rate (%)")
    axis.set_title(f"Test set {TEST_YEARS[0]}-{TEST_YEARS[-1]}: {MODEL_LABELS[preferred['model']]}, "
                   f"{preferred['specification']} specification")
    save_figure(figure, "fig_11_stage1_predicted_vs_actual")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    panel = pd.read_csv(PROCESSED_DATA_DIR / "panel_stage1.csv")
    feature_check = panel[STRUCTURAL_FEATURES].isna().sum().sum()
    assert feature_check == 0, "structural features must be complete after imputation"

    print_section("SAMPLE AND SPLITS")
    sample = panel.dropna(subset=[LAGGED_TARGET_COLUMN]).reset_index(drop=True)
    rows = {
        "train": sample[sample["year"].isin(TRAIN_YEARS)],
        "validation": sample[sample["year"] == VALIDATION_YEAR],
        "train_validation": sample[sample["year"] <= VALIDATION_YEAR],
        "test": sample[sample["year"].isin(TEST_YEARS)].reset_index(drop=True),
    }
    print(f"  panel: {len(panel)} region-years; {len(panel) - len(sample)} without a lagged target are left out, "
          f"so every baseline and model uses the same {len(sample)} rows ({sample['geo'].nunique()} regions)")
    for name, subset in rows.items():
        print(f"  {name:17s} target years {subset['year'].min()}-{subset['year'].max()}: {len(subset):5d} rows, "
              f"{subset['geo'].nunique()} regions, mean target {subset[TARGET_COLUMN].mean():.2f}%, sd {subset[TARGET_COLUMN].std():.2f}")

    print_section("BASELINES")
    baselines = evaluate_baselines(rows)

    print_section("FIVE MODELS x TWO SPECIFICATIONS (tuned on 2023, GroupKFold on 2016-2022, tested on 2024-2025)")
    results = {specification: fit_and_evaluate(rows, specification, numeric_features)
               for specification, numeric_features in SPECIFICATIONS.items()}

    comparison = comparison_table(baselines, results, rows["test"])
    print_section("TABLE: MODEL COMPARISON")
    with pd.option_context("display.width", 250):
        print(comparison.round(3).to_string(index=False))
    save_table(comparison, "tab_17_stage1_model_comparison")

    hyperparameters = pd.DataFrame([
        {"specification": specification, "model": MODEL_LABELS[key], "grid_points": models[key]["grid_points"],
         "tuned_parameters": json.dumps(models[key]["parameters"]) if models[key]["parameters"] else "none (no hyperparameter)",
         "validation_rmse_2023": models[key]["validation_rmse"]}
        for specification, models in results.items() for key in MODEL_KEYS])
    save_table(hyperparameters, "tab_18_stage1_hyperparameters")

    # ---- Preferred models (lowest test RMSE, interpretability as tiebreaker) -----
    print_section("PREFERRED MODEL")
    preferred_by_specification, tied_by_specification = {}, {}
    for specification, models in results.items():
        preferred_by_specification[specification], tied_by_specification[specification] = select_preferred_model(
            {key: models[key]["test"]["rmse"] for key in MODEL_KEYS}, TIE_TOLERANCE)
        print(f"  {specification}: preferred = {MODEL_LABELS[preferred_by_specification[specification]]} "
              f"(test RMSE {models[preferred_by_specification[specification]]['test']['rmse']:.3f}); models within "
              f"{TIE_TOLERANCE} points of the best: {[MODEL_LABELS[key] for key in tied_by_specification[specification]]}")
    # Overall preferred model. Selection rule: lowest test RMSE, interpretability as the
    # tiebreaker. If the preferred models of the two specifications are still tied (same
    # model family, RMSE within the tolerance), the tie is broken by evidence of robustness:
    # first whether the gain over persistence is reliable (bootstrap interval below zero),
    # then the lower GroupKFold RMSE (generalisation to unseen regions).
    rmse_of = {spec: results[spec][preferred_by_specification[spec]]["test"]["rmse"] for spec in SPECIFICATIONS}
    comparison_lookup = comparison.set_index(["specification", "model"])
    candidate_facts = {}
    for spec in SPECIFICATIONS:
        key = preferred_by_specification[spec]
        candidate_facts[spec] = {
            "test_rmse": rmse_of[spec],
            "interpretability_rank": MODEL_KEYS.index(key),
            "reliably_better_than_persistence":
                comparison_lookup.loc[(spec, MODEL_LABELS[key]), "reliably_better_than_persistence"] == "yes",
            "group_kfold_rmse": results[spec][key]["group_kfold"]["rmse"],
        }
    best_rmse = min(rmse_of.values())
    tied_specifications = [spec for spec in SPECIFICATIONS if rmse_of[spec] - best_rmse <= TIE_TOLERANCE]
    overall_specification = min(tied_specifications, key=lambda spec: (
        candidate_facts[spec]["interpretability_rank"],
        not candidate_facts[spec]["reliably_better_than_persistence"],
        candidate_facts[spec]["group_kfold_rmse"]))
    preferred = {"specification": overall_specification, "model": preferred_by_specification[overall_specification]}
    selection_reasons = [
        "test RMSE: " + ", ".join(f"{spec} {rmse_of[spec]:.3f}" for spec in SPECIFICATIONS)
        + (f" (tied within {TIE_TOLERANCE} points)" if len(tied_specifications) > 1 else ""),
        "interpretability: " + ", ".join(f"{spec} = {MODEL_LABELS[preferred_by_specification[spec]]}" for spec in SPECIFICATIONS),
        "gain over persistence reliable (95% bootstrap interval below zero): "
        + ", ".join(f"{spec} {'yes' if candidate_facts[spec]['reliably_better_than_persistence'] else 'no'}" for spec in SPECIFICATIONS),
        "GroupKFold RMSE on unseen regions: "
        + ", ".join(f"{spec} {candidate_facts[spec]['group_kfold_rmse']:.3f}" for spec in SPECIFICATIONS),
    ]
    # One sentence that states why this model is preferred, built from the facts above.
    preferred_name = f"{in_sentence(MODEL_LABELS[preferred['model']])} in the {overall_specification} specification"
    if len(tied_specifications) == 1:
        selection_sentence = (f"The preferred model is {preferred_name}: it has the lowest test RMSE "
                              f"({rmse_of[overall_specification]:.2f} points) by more than the tolerance of "
                              f"{TIE_TOLERANCE} points.")
    else:
        other = next(spec for spec in tied_specifications if spec != overall_specification)
        chosen_facts, other_facts = candidate_facts[overall_specification], candidate_facts[other]
        if chosen_facts["interpretability_rank"] < other_facts["interpretability_rank"]:
            why = "it is the more interpretable of the two"
        else:
            arguments = []
            if chosen_facts["reliably_better_than_persistence"] and not other_facts["reliably_better_than_persistence"]:
                arguments.append("its gain over persistence is statistically reliable (the 95% bootstrap interval of "
                                 f"the RMSE difference lies below zero), which is not the case for the {other} version")
            if chosen_facts["group_kfold_rmse"] < other_facts["group_kfold_rmse"]:
                arguments.append("it generalises better to regions it has not seen (GroupKFold RMSE "
                                 f"{chosen_facts['group_kfold_rmse']:.2f} against {other_facts['group_kfold_rmse']:.2f})")
            why = " and ".join(arguments) if arguments else "of the order of the tiebreakers"
        selection_sentence = (
            f"The best models of the two specifications are tied on test RMSE ({rmse_of['structural']:.2f} structural, "
            f"{rmse_of['autoregressive']:.2f} autoregressive, within the tolerance of {TIE_TOLERANCE} points). "
            f"The preferred model is {preferred_name} because {why}.")
    preferred["selection_sentence"] = selection_sentence
    print(f"  overall preferred model: {MODEL_LABELS[preferred['model']]}, {preferred['specification']} specification "
          f"(test RMSE {rmse_of[overall_specification]:.3f} vs persistence {baselines['persistence']['test']['rmse']:.3f})")
    for reason in selection_reasons:
        print(f"    - {reason}")
    print(f"  {selection_sentence}")
    figure_model_comparison(comparison, baselines, preferred)

    # ---- Linear models: coefficients, VIF, diagnostics, LASSO survivors ----------
    print_section("LINEAR MODELS: OLS COEFFICIENTS (HC3), VIF, LASSO")
    ols_coefficients, vif_table, diagnostics = interpret_ols(rows, results)
    structural_coefficients = ols_coefficients[ols_coefficients["specification"] == "structural"]
    print(structural_coefficients[["label", "coefficient", "robust_se", "p_value", "effect_of_1sd"]].round(3).to_string(index=False))
    save_table(ols_coefficients, "tab_19_stage1_ols_coefficients", float_format="%.4f")
    print("\n  VIF, structural specification:")
    print(vif_table[vif_table["specification"] == "structural"][["label", "vif_numeric_features", "vif_with_country_dummies"]]
          .sort_values("vif_numeric_features", ascending=False).round(1).to_string(index=False))
    save_table(vif_table, "tab_20_stage1_ols_vif", float_format="%.2f")
    figure_ols_diagnostics(diagnostics)

    lasso_table = lasso_coefficients(results)
    save_table(lasso_table, "tab_21_stage1_lasso_coefficients", float_format="%.4f")
    for specification in SPECIFICATIONS:
        part = lasso_table[lasso_table["specification"] == specification]
        survivors = part[(part["survives"] == "yes") & ~part["term"].str.startswith("country_")]
        country_survivors = int(((part["survives"] == "yes") & part["term"].str.startswith("country_")).sum())
        print(f"\n  LASSO {specification} (alpha = {part['alpha'].iloc[0]}): {len(survivors)} of "
              f"{int((~part['term'].str.startswith('country_')).sum())} numeric features survive, plus "
              f"{country_survivors} of {int(part['term'].str.startswith('country_').sum())} country dummies:")
        print(survivors.reindex(survivors["standardised_coefficient"].abs().sort_values(ascending=False).index)
              [["label", "standardised_coefficient"]].round(3).to_string(index=False))

    figure_decision_tree(results)

    # ---- Permutation importance and partial dependence ---------------------------
    print_section("PERMUTATION IMPORTANCE ON THE TEST SET")
    importance_parts = []
    for specification, numeric_features in SPECIFICATIONS.items():
        feature_columns = numeric_features + CATEGORICAL_FEATURES
        model_key = preferred_by_specification[specification]
        importance = permutation_importance(
            results[specification][model_key]["pipeline"], rows["test"][feature_columns], rows["test"][TARGET_COLUMN],
            scoring="neg_root_mean_squared_error", n_repeats=PERMUTATION_REPEATS, random_state=RANDOM_SEED)
        table = pd.DataFrame({
            "specification": specification, "model": MODEL_LABELS[model_key], "feature": feature_columns,
            "label": [feature_label(feature) for feature in feature_columns],
            "group": [FEATURE_GROUP.get(feature, "autoregressive" if feature == LAGGED_TARGET_COLUMN else "context")
                      for feature in feature_columns],
            "rmse_increase": importance.importances_mean, "rmse_increase_sd": importance.importances_std,
        }).sort_values("rmse_increase", ascending=False).reset_index(drop=True)
        table["rank"] = table.index + 1
        importance_parts.append(table)
        print(f"  {specification} ({MODEL_LABELS[model_key]}):")
        print(table.head(10)[["rank", "label", "group", "rmse_increase", "rmse_increase_sd"]].round(3).to_string(index=False))
    importance_table = pd.concat(importance_parts, ignore_index=True)
    save_table(importance_table, "tab_22_stage1_permutation_importance")
    figure_permutation_importance(importance_table, preferred_by_specification)
    figure_partial_dependence(rows, results, preferred_by_specification)

    # ---- Error analysis of the preferred model -----------------------------------
    print_section(f"ERROR ANALYSIS, PREFERRED MODEL ({MODEL_LABELS[preferred['model']]}, {preferred['specification']})")
    test_rows = rows["test"].copy()
    test_rows["predicted"] = results[preferred["specification"]][preferred["model"]]["test_prediction"]
    test_rows["residual"] = test_rows[TARGET_COLUMN] - test_rows["predicted"]   # > 0: under-prediction
    high_need_threshold = float(test_rows[TARGET_COLUMN].quantile(0.75))

    actual_test = test_rows[TARGET_COLUMN].to_numpy()
    preferred_label = f"{MODEL_LABELS[preferred['model']]} ({preferred['specification']})"
    error_direction = pd.DataFrame(
        [error_direction_row(f"{MODEL_LABELS[key]} ({spec})", actual_test,
                             results[spec][key]["test_prediction"], high_need_threshold)
         for spec, key in preferred_by_specification.items()]
        + [error_direction_row(MODEL_LABELS["persistence"], actual_test,
                               baselines["persistence"]["test_prediction"], high_need_threshold)])
    error_direction.insert(1, "is_preferred_overall", np.where(error_direction["model"] == preferred_label, "yes", "no"))
    error_direction.insert(2, "high_need_threshold_pct", high_need_threshold)
    print(error_direction.set_index("model").T.to_string(float_format=lambda value: f"{value:.2f}"))
    save_table(error_direction, "tab_23_stage1_error_direction")

    def residual_summary(group_column: str) -> pd.DataFrame:
        grouped = test_rows.groupby(group_column, observed=True)
        return pd.DataFrame({
            "region_years": grouped.size(),
            "mean_actual": grouped[TARGET_COLUMN].mean(),
            "mean_error_bias": grouped["residual"].mean(),
            "mae": grouped["residual"].apply(lambda r: r.abs().mean()),
            "rmse": grouped["residual"].apply(lambda r: np.sqrt((r ** 2).mean())),
            "under_predicted_n": grouped["residual"].apply(lambda r: int((r > 0).sum())),
            "over_predicted_n": grouped["residual"].apply(lambda r: int((r < 0).sum())),
        }).reset_index()

    residuals_by_country = residual_summary("country").sort_values("rmse", ascending=False)
    residuals_by_country.insert(1, "country_name", residuals_by_country["country"].map(
        test_rows.drop_duplicates("country").set_index("country")["country_name"]))
    print("\n  Residuals by country (sorted by RMSE):")
    print(residuals_by_country.round(2).to_string(index=False))
    save_table(residuals_by_country, "tab_24_stage1_residuals_by_country")

    gdp = np.exp(test_rows["log_gdp_pps_per_inhabitant_lag1"])
    tercile_edges = gdp.quantile([1 / 3, 2 / 3]).to_numpy()
    test_rows["gdp_tercile"] = pd.cut(
        gdp, [-np.inf, *tercile_edges, np.inf],
        labels=[f"low (up to {tercile_edges[0]:,.0f} PPS)", f"middle ({tercile_edges[0]:,.0f} to {tercile_edges[1]:,.0f} PPS)",
                f"high (above {tercile_edges[1]:,.0f} PPS)"])
    residuals_by_gdp = residual_summary("gdp_tercile")
    print("\n  Residuals by tercile of GDP per inhabitant (t-1):")
    print(residuals_by_gdp.round(2).to_string(index=False))
    save_table(residuals_by_gdp, "tab_25_stage1_residuals_by_gdp_tercile")

    largest_errors = describe_largest_errors(test_rows, panel)
    print("\n  Ten largest test errors:")
    with pd.option_context("display.width", 250, "display.max_colwidth", 95):
        print(largest_errors.drop(columns=["country", "previous_year"]).round(1).to_string(index=False))
    save_table(largest_errors, "tab_26_stage1_ten_largest_errors", float_format="%.2f")
    figure_predicted_vs_actual(test_rows, preferred, largest_errors)

    main_row = error_direction[error_direction["model"] == preferred_label].iloc[0]
    persistence_row = error_direction[error_direction["model"] == MODEL_LABELS["persistence"]].iloc[0]

    # Did the direction of travel change between the fitting years and the test years?
    fit_rows = rows["train_validation"]
    mean_change_fit_years = float((fit_rows[TARGET_COLUMN] - fit_rows[LAGGED_TARGET_COLUMN]).mean())
    mean_change_test_years = float((test_rows[TARGET_COLUMN] - test_rows[LAGGED_TARGET_COLUMN]).mean())
    print(f"\n  Mean year-on-year change of the target: {mean_change_fit_years:+.2f} points in the fitting years "
          f"{fit_rows['year'].min()}-{fit_rows['year'].max()}, {mean_change_test_years:+.2f} in the test years")
    if main_row["mean_error_bias"] > 0.2 and mean_change_test_years - mean_change_fit_years > 0.2:
        drift_sentence = ("The model was fitted on years in which the rate was falling and it carries that decline "
                          "into the test years, when the fall had stopped, which is why it predicts too low on average.")
    elif main_row["mean_error_bias"] < -0.2 and mean_change_test_years - mean_change_fit_years < -0.2:
        drift_sentence = ("The model was fitted on years in which the rate was rising faster than in the test "
                          "years, which is why it predicts too high on average.")
    else:
        drift_sentence = "The average error of the model is small relative to this difference."
    worst_country, best_gdp = residuals_by_country.iloc[0], residuals_by_gdp.sort_values("rmse").iloc[0]
    # How often does each attribute occur among the ten largest errors? Attributes that carry
    # a number (size of the move, population, count of imputed features) are grouped first.
    attribute_groups = {
        r"rate moved .* points in one year": "large one-year move in the rate",
        r"small population .*": "small population",
        r"\d+ imputed feature\(s\)": "imputed features",
    }
    attributes = largest_errors["possible_reasons"].str.split("; ").explode()
    for pattern, group_name in attribute_groups.items():
        attributes = attributes.str.replace(pattern, group_name, regex=True)
    reason_counts = attributes.value_counts()
    write_caption(
        "fig_11_stage1_predicted_vs_actual",
        "Predicted vs actual youth unemployment on the test years, preferred model",
        f"""Each point is one region-year of {TEST_YEARS[0]}-{TEST_YEARS[-1]} ({len(test_rows)} in total); points on
        the line are predicted exactly. The preferred model has a mean error of {main_row['mean_error_bias']:+.2f}
        points (positive means the model predicts too low on average). The target changed by
        {mean_change_fit_years:+.2f} points a year on average in the fitting years and by
        {mean_change_test_years:+.2f} in the test years. {drift_sentence} It under-predicts
        {int(main_row['under_predicted_n'])} region-years ({main_row['under_predicted_pct']:.0f}%) by
        {main_row['mean_under_prediction']:.2f} points on average and over-predicts
        {int(main_row['over_predicted_n'])} by {main_row['mean_over_prediction']:.2f} points;
        {int(main_row['under_by_more_than_3_points'])} under-predictions and
        {int(main_row['over_by_more_than_3_points'])} over-predictions exceed {LARGE_ERROR_THRESHOLD:.0f} points
        (persistence: {int(persistence_row['under_by_more_than_3_points'])} and
        {int(persistence_row['over_by_more_than_3_points'])}). For the quarter of region-years with the highest
        actual rates (at least {high_need_threshold:.1f}%), the RMSE is {main_row['rmse_high_need_regions']:.2f}
        points against {main_row['rmse_other_regions']:.2f} elsewhere, and the model places
        {int(main_row['high_need_correctly_flagged'])} of these {int(main_row['high_need_region_years'])} above the
        threshold, misses {int(main_row['high_need_missed'])} and raises {int(main_row['false_alarms'])} false
        alarms (persistence: {int(persistence_row['high_need_correctly_flagged'])},
        {int(persistence_row['high_need_missed'])} and {int(persistence_row['false_alarms'])}). By country the
        error is largest in {worst_country['country_name']} (RMSE {worst_country['rmse']:.2f} on
        {int(worst_country['region_years'])} region-years); by income it is smallest in the
        {best_gdp['gdp_tercile'].split(' (')[0]} GDP tercile (RMSE {best_gdp['rmse']:.2f}). Among the ten largest
        errors (labelled: the five largest), the attributes found most often are
        {join_names([f"{reason} ({count})" for reason, count in reason_counts.head(3).items()])}; see tab_26.""",
    )

    # Test predictions of every model, for the residual map (06) and for auditing.
    predictions = rows["test"][["geo", "region_name", "country", "year", TARGET_COLUMN, "target_low_reliability"]].copy()
    predictions["baseline_persistence"] = baselines["persistence"]["test_prediction"]
    predictions["baseline_country_mean"] = baselines["country_mean"]["test_prediction"]
    for specification, models in results.items():
        for key in MODEL_KEYS:
            predictions[f"{specification}_{key}"] = models[key]["test_prediction"]
    predictions["preferred_prediction"] = test_rows["predicted"].to_numpy()
    predictions["preferred_residual"] = test_rows["residual"].to_numpy()
    save_table(predictions, "tab_28_stage1_test_predictions")

    # ---- Robustness checks --------------------------------------------------------
    print_section("ROBUSTNESS CHECKS (preferred model of each specification, hyperparameters of the main run)")
    robustness = robustness_checks(panel, results, preferred_by_specification)
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(robustness.round(3).to_string(index=False))
    save_table(robustness, "tab_27_stage1_robustness")

    # ---- Summary -------------------------------------------------------------------
    print_section("SUMMARY OF STAGE 1")
    persistence_rmse = baselines["persistence"]["test"]["rmse"]
    summary = {
        "sample_rows": len(sample), "train_rows": len(rows["train"]), "validation_rows": len(rows["validation"]),
        "test_rows": len(rows["test"]), "tie_tolerance_points": TIE_TOLERANCE,
        "persistence_test_rmse": persistence_rmse,
        "country_mean_test_rmse": baselines["country_mean"]["test"]["rmse"],
        "preferred_overall": {"specification": preferred["specification"], "model": preferred["model"],
                              "model_label": MODEL_LABELS[preferred["model"]],
                              "test": results[preferred["specification"]][preferred["model"]]["test"],
                              "parameters": results[preferred["specification"]][preferred["model"]]["parameters"]},
        "preferred_by_specification": {
            specification: {
                "model": key, "model_label": MODEL_LABELS[key], "tied_models": tied_by_specification[specification],
                "test": results[specification][key]["test"],
                "group_kfold": results[specification][key]["group_kfold"],
                "validation_rmse": results[specification][key]["validation_rmse"],
                "parameters": results[specification][key]["parameters"],
                "test_rmse_vs_persistence_pct": 100 * (results[specification][key]["test"]["rmse"] / persistence_rmse - 1),
            } for specification, key in preferred_by_specification.items()},
        "tuned_parameters": {specification: {key: models[key]["parameters"] for key in MODEL_KEYS}
                             for specification, models in results.items()},
        "preferred_overall_selection_reasons": selection_reasons,
        "preferred_overall_selection_sentence": preferred["selection_sentence"],
        "mean_yearly_change_fit_years": mean_change_fit_years,
        "mean_yearly_change_test_years": mean_change_test_years,
        "error_direction": error_direction.set_index("model").to_dict(orient="index"),
    }
    (TABLES_DIR / "stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for specification, entry in summary["preferred_by_specification"].items():
        print(f"  {specification:14s}: {entry['model_label']}, test RMSE {entry['test']['rmse']:.3f} "
              f"({entry['test_rmse_vs_persistence_pct']:+.1f}% vs persistence), MAE {entry['test']['mae']:.3f}, "
              f"R2 {entry['test']['r2']:.3f}; GroupKFold RMSE {entry['group_kfold']['rmse']:.3f}")
    print(f"  persistence baseline: test RMSE {persistence_rmse:.3f}; country-mean baseline: "
          f"{summary['country_mean_test_rmse']:.3f}")
    print(f"  preferred overall: {summary['preferred_overall']['model_label']} ({preferred['specification']})")
    for label, entry in summary["error_direction"].items():
        print(f"    {label}: mean error {entry['mean_error_bias']:+.2f}, under-predicted {entry['under_predicted_pct']:.0f}%, "
              f"under by >3 points {entry['under_by_more_than_3_points']}, over by >3 points {entry['over_by_more_than_3_points']}, "
              f"high-need flagged {entry['high_need_correctly_flagged']}/{entry['high_need_region_years']}, "
              f"false alarms {entry['false_alarms']}")
    print("  saved outputs/tables/stage1_summary.json")


if __name__ == "__main__":
    main()
