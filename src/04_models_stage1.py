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
    Tuning          tree, forest and boosting: grid search scored on the 2023 validation year.
                    LASSO: the penalty alpha is chosen by 5-fold cross-validation grouped by
                    region on the training years; the alpha that would minimise the 2023
                    validation error is reported next to it, because the two differ.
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

Writes (outputs/tables/)
    tab_17_stage1_model_comparison        baselines and 5 models x 2 specifications
    tab_18_stage1_hyperparameters         tuned values, how they were chosen, validation RMSE
    tab_19_stage1_ols_coefficients        OLS with standard errors clustered by region, the VIF of each
                                          feature and the tests of the regression assumptions
    tab_20_stage1_ols_vif                 variance inflation factors
    tab_21_stage1_lasso_coefficients      coefficients that survive the LASSO penalty, for both alphas
    tab_22_stage1_permutation_importance  on the test set, preferred model of each specification
    tab_23_stage1_error_direction         under- vs over-prediction, preferred model vs persistence
    tab_24_stage1_residuals_by_country    test residuals by country
    tab_25_stage1_residuals_by_gdp_tercile
    tab_26_stage1_ten_largest_errors      with region names and possible reasons
    tab_27_stage1_robustness              robustness checks (appendix), each with a bootstrap interval
    tab_28_stage1_test_predictions        test-set predictions of every model (input of the residual map)
    tab_35_stage1_indicator_groups        the research question group by group: how each group of indicators
                                          predicts on its own, in which direction, and what is lost without it

Writes (outputs/summaries/)
    stage1_summary.json                   preferred models and headline numbers

Writes (outputs/figures/)
    fig_06_stage1_model_comparison, fig_07_stage1_ols_diagnostics, fig_08_stage1_decision_tree,
    fig_09_stage1_permutation_importance, fig_10_stage1_partial_dependence,
    fig_11_stage1_predicted_vs_actual, and their captions in captions.md

Run from the repository root:  python src/04_models_stage1.py   (several minutes, see README)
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
from statsmodels.stats.stattools import durbin_watson

from modelling import (
    BOOTSTRAP_REPETITIONS,
    FOREST_TREES,
    HIGH_NEED_QUANTILE,
    LARGE_ERROR_THRESHOLD,
    LARGE_OVER_COLUMN,
    LARGE_UNDER_COLUMN,
    MODEL_KEYS,
    MODEL_LABELS,
    PARTIAL_DEPENDENCE_GRID_POINTS,
    PARTIAL_DEPENDENCE_PERCENTILES,
    PERMUTATION_REPEATS,
    SIGNIFICANCE_LEVEL,
    SMALL_POPULATION_THRESHOLD,
    STAGE1_PARAMETER_GRIDS,
    STAGE1_SPECIFICATIONS,
    TIE_TOLERANCE,
    baseline_group_kfold_metrics,
    bootstrap_rmse_difference,
    country_mean_prediction,
    error_direction_row,
    fit_and_predict,
    group_kfold_metrics,
    lowest_rate_in_high_need_group,
    persistence_prediction,
    rank_by_importance,
    regions_held_out_prediction,
    regression_metrics,
    select_preferred_model,
    transformed_feature_names,
    tune_on_validation,
    tune_with_group_kfold,
)
from utils import (
    COLOR_BLUE,
    COLOR_ORANGE,
    COLOR_TEXT,
    COLOR_TEXT_MUTED,
    COVID_TARGET_YEARS,
    DEMOGRAPHIC_FEATURES,
    DIGITAL_FEATURES,
    ECONOMIC_FEATURES,
    EDUCATION_FEATURES,
    FEATURE_GROUP,
    LAGGED_TARGET_COLUMN,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    ROBUSTNESS_LAGGED_TARGET_COLUMN,
    ROBUSTNESS_TARGET_COLUMN,
    STAGE1_TEST_YEARS,
    STAGE1_TRAIN_YEARS,
    STAGE1_VALIDATION_YEAR,
    STRUCTURAL_FEATURES,
    TARGET_COLUMN,
    apply_plot_style,
    feature_label,
    require_file,
    in_sentence,
    join_names,
    print_section,
    save_figure,
    save_table,
    write_caption,
    write_summary,
)

apply_plot_style()
import matplotlib.pyplot as plt  # noqa: E402  (imported after the backend is set)

# --------------------------------------------------------------------------- #
# Design constants
# --------------------------------------------------------------------------- #
TRAIN_YEARS, VALIDATION_YEAR, TEST_YEARS = STAGE1_TRAIN_YEARS, STAGE1_VALIDATION_YEAR, STAGE1_TEST_YEARS
CATEGORICAL_FEATURES = ["country"]
SPECIFICATIONS = STAGE1_SPECIFICATIONS   # structural; autoregressive = structural + lagged target
# How the hyperparameters of a model were chosen (column 'tuned_by' of tab_18 and tab_21).
TUNED_ON_VALIDATION = f"{VALIDATION_YEAR} validation year"
TUNED_BY_CROSS_VALIDATION = f"5-fold cross-validation by region, {TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]}"
# The average error of a model and a change in the yearly trend are called notable above this size (points).
NOTABLE_DIFFERENCE_POINTS = 0.2
VALIDATION_RMSE_COLUMN = f"validation_rmse_{VALIDATION_YEAR}"
FIT_YEARS_TEXT = f"{TRAIN_YEARS[0]}-{VALIDATION_YEAR}"       # years of the final fit (training + validation)
TEST_YEARS_TEXT = f"{TEST_YEARS[0]}-{TEST_YEARS[-1]}"
COVID_YEARS_TEXT = f"{COVID_TARGET_YEARS[0]}-{COVID_TARGET_YEARS[-1]}"
# Regression checks.
# Durbin-Watson: 2 means that consecutive residuals are uncorrelated; values inside this
# range are commonly read as "no relevant autocorrelation".
DURBIN_WATSON_ACCEPTABLE = (1.5, 2.5)
# Terms of the linear regression that are read per unit instead of per standard deviation:
# a 0/1 flag has no meaningful standard deviation, and year is a time index.
TERMS_READ_PER_UNIT = ("covid_flag", "year")
PERCENTILES_TEXT = (f"{100 * PARTIAL_DEPENDENCE_PERCENTILES[0]:.0f}th to "
                    f"{100 * PARTIAL_DEPENDENCE_PERCENTILES[1]:.0f}th percentile")
# Labels of the robustness checks that other code looks up by name.
CHECK_MAIN_RUN = "main run"
CHECK_TEST_RELIABLE = "main run, test rows without the low-reliability flag"
CHECK_TEST_FLAGGED = "main run, test rows with the low-reliability flag"
CHECK_DROP_FLAGGED = "drop low-reliability (u) rows from training and test"

# The groups of indicators named in the research question (demography is the fourth group in the data).
INDICATOR_GROUPS = {"economy and labour market": ECONOMIC_FEATURES, "education": EDUCATION_FEATURES,
                    "digital adoption": DIGITAL_FEATURES, "demography": DEMOGRAPHIC_FEATURES}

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


# --------------------------------------------------------------------------- #
# Fitting and evaluating the models
# --------------------------------------------------------------------------- #
def rmse_by_test_year(test_rows: pd.DataFrame, test_prediction: np.ndarray) -> dict:
    """Test RMSE of each test year separately."""
    return {year: regression_metrics(test_rows.loc[test_rows["year"] == year, TARGET_COLUMN],
                                     test_prediction[(test_rows["year"] == year).to_numpy()])["rmse"]
            for year in TEST_YEARS}


def fit_final_model(model_key: str, parameters: dict, numeric_features: list[str], rows: dict) -> dict:
    """Refit with fixed parameters on training + validation years and evaluate on the test years."""
    pipeline, test_prediction = fit_and_predict(model_key, parameters, numeric_features, CATEGORICAL_FEATURES,
                                                rows["train_validation"], rows["test"], TARGET_COLUMN)
    return {"parameters": parameters, "pipeline": pipeline, "test_prediction": test_prediction,
            "test": regression_metrics(rows["test"][TARGET_COLUMN], test_prediction),
            "test_rmse_by_year": rmse_by_test_year(rows["test"], test_prediction)}


def validation_rmse_of(model_key: str, parameters: dict, numeric_features: list[str], rows: dict) -> float:
    """RMSE on the validation year of the model fitted on the training years."""
    _, validation_prediction = fit_and_predict(model_key, parameters, numeric_features, CATEGORICAL_FEATURES,
                                               rows["train"], rows["validation"], TARGET_COLUMN)
    return regression_metrics(rows["validation"][TARGET_COLUMN], validation_prediction)["rmse"]


def fit_and_evaluate(rows: dict, specification: str, numeric_features: list[str]) -> dict:
    """Tune, cross-validate, refit and test the five models of one specification.

    'rows' holds the row subsets 'train', 'validation', 'train_validation' and 'test'.
    Returns a dict per model: tuned parameters, how they were chosen, validation /
    GroupKFold / test metrics, test predictions and the fitted final pipeline. The LASSO
    entry also holds, under 'alternative', the model with the alpha chosen on the
    validation year.
    """
    results = {}
    for model_key in MODEL_KEYS:
        grid = STAGE1_PARAMETER_GRIDS[model_key]
        parameters, grid_table = tune_on_validation(
            model_key, grid, numeric_features, CATEGORICAL_FEATURES, rows["train"], rows["validation"], TARGET_COLUMN)
        tuned_by, alternative = TUNED_ON_VALIDATION, None
        if model_key == "lasso":
            # The penalty of the LASSO is chosen by cross-validation. One validation year is a
            # small and noisy basis for a penalty that decides which coefficients survive, so
            # the alpha it would give is kept only for comparison.
            alternative = {"tuned_by": TUNED_ON_VALIDATION,
                           "validation_rmse": float(grid_table["validation_rmse"].min()),
                           **fit_final_model(model_key, parameters, numeric_features, rows)}
            parameters, _ = tune_with_group_kfold(
                model_key, grid, numeric_features, CATEGORICAL_FEATURES, rows["train"], TARGET_COLUMN)
            tuned_by = TUNED_BY_CROSS_VALIDATION
        results[model_key] = {
            "grid_points": len(grid_table), "tuned_by": tuned_by,
            "validation_rmse": validation_rmse_of(model_key, parameters, numeric_features, rows),
            "group_kfold": group_kfold_metrics(
                model_key, parameters, numeric_features, CATEGORICAL_FEATURES, rows["train"], TARGET_COLUMN),
            **fit_final_model(model_key, parameters, numeric_features, rows),
        }
        if alternative is not None:
            results[model_key]["alternative"] = alternative
        entry = results[model_key]
        print(f"  {specification:14s} {MODEL_LABELS[model_key]:24s} validation RMSE {entry['validation_rmse']:.3f} | "
              f"GroupKFold RMSE {entry['group_kfold']['rmse']:.3f} | test RMSE {entry['test']['rmse']:.3f}  "
              f"MAE {entry['test']['mae']:.3f}  R2 {entry['test']['r2']:.3f} | {parameters}")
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
            "test_rmse_by_year": rmse_by_test_year(test, prediction["test"]),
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
        # Is the model significantly better than persistence on the test set? (bootstrap over regions)
        interval_low, interval_high = ((0.0, 0.0) if key == "persistence" else bootstrap_rmse_difference(
            actual, entry["test_prediction"], persistence_test_prediction, regions))
        return {
            "rmse_minus_persistence": entry["test"]["rmse"] - baselines["persistence"]["test"]["rmse"],
            "rmse_minus_persistence_ci95_low": interval_low, "rmse_minus_persistence_ci95_high": interval_high,
            "specification": specification, "model": MODEL_LABELS[key],
            VALIDATION_RMSE_COLUMN: entry["validation_rmse"],
            "test_rmse": entry["test"]["rmse"], "test_mae": entry["test"]["mae"], "test_r2": entry["test"]["r2"],
            **{f"test_rmse_{year}": entry["test_rmse_by_year"][year] for year in TEST_YEARS},
            "group_kfold_rmse": entry["group_kfold"]["rmse"], "group_kfold_rmse_fold_sd": entry["group_kfold"]["rmse_fold_sd"],
            "group_kfold_mae": entry["group_kfold"]["mae"], "group_kfold_r2": entry["group_kfold"]["r2"],
        }
    table_rows = [as_row("baseline", key, entry) for key, entry in baselines.items()]
    for specification, models in results.items():
        table_rows += [as_row(specification, key, models[key]) for key in MODEL_KEYS]
    table = pd.DataFrame(table_rows)
    persistence_rmse = baselines["persistence"]["test"]["rmse"]
    table["test_rmse_vs_persistence_pct"] = 100 * (table["test_rmse"] / persistence_rmse - 1)
    table["significantly_better_than_persistence"] = np.where(table["rmse_minus_persistence_ci95_high"] < 0, "yes", "no")
    # Put the identifying columns and the headline metrics first.
    leading = ["specification", "model", VALIDATION_RMSE_COLUMN, "test_rmse", "test_mae", "test_r2"]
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

    Returns the coefficient table, the VIF table and, per specification, the fitted
    values, residuals and test statistics. Standard errors are clustered by region: they
    are robust to heteroscedasticity and to the correlation between the years of one
    region, which appears up to eight times in the fitting sample.

    The five assumptions of the linear regression each have a check: linearity (residuals
    against fitted values, fig_07), independence (Durbin-Watson), constant variance
    (Breusch-Pagan), no multicollinearity (VIF) and normal residuals (Q-Q plot, Shapiro-Wilk).
    """
    fit_rows = rows["train_validation"]
    countries = sorted(fit_rows["country"].unique())
    coefficient_parts, vif_parts, diagnostics = [], [], {}
    for specification, numeric_features in SPECIFICATIONS.items():
        design = ols_design_matrix(fit_rows, numeric_features, countries)
        target = fit_rows[TARGET_COLUMN]
        plain_fit = sm.OLS(target, design).fit()
        robust_fit = plain_fit.get_robustcov_results(cov_type="cluster", groups=pd.factorize(fit_rows["geo"])[0])

        # The statsmodels fit is the same model as the scikit-learn OLS pipeline: check it.
        test_design = ols_design_matrix(rows["test"], numeric_features, countries)
        assert np.allclose(plain_fit.predict(test_design), results[specification]["ols"]["test_prediction"], atol=1e-6)

        breusch_pagan_statistic, breusch_pagan_p, _, _ = het_breuschpagan(plain_fit.resid, design)
        shapiro_statistic, shapiro_p = stats.shapiro(plain_fit.resid)
        # Durbin-Watson compares each residual with the one before it, so the rows need an
        # order: by region and year, which makes neighbours consecutive years of one region.
        rows_by_region_and_year = fit_rows.sort_values(["geo", "year"]).index
        durbin_watson_statistic = float(durbin_watson(plain_fit.resid.loc[rows_by_region_and_year]))

        # VIF of each numeric feature: (a) among the numeric features, (b) in the full
        # design, i.e. also given the country dummies.
        numeric_design = sm.add_constant(fit_rows[numeric_features].astype(float))
        vif_table = pd.DataFrame({
            "specification": specification, "feature": numeric_features,
            "label": [feature_label(feature) for feature in numeric_features],
            "vif_numeric_features": [variance_inflation_factor(numeric_design.to_numpy(), index + 1)
                                     for index in range(len(numeric_features))],
            "vif_with_country_dummies": [variance_inflation_factor(design.to_numpy(), design.columns.get_loc(feature))
                                         for feature in numeric_features],
        })
        vif_parts.append(vif_table)

        confidence = robust_fit.conf_int()
        table = pd.DataFrame({
            "specification": specification, "term": design.columns,
            "coefficient": robust_fit.params, "clustered_se": robust_fit.bse, "t": robust_fit.tvalues,
            "p_value": robust_fit.pvalues, "ci_low": confidence[:, 0], "ci_high": confidence[:, 1],
        })
        table = table[~table["term"].str.startswith("country_")].copy()
        table["label"] = table["term"].map(lambda term: "Constant" if term == "const" else feature_label(term))
        # How to read a coefficient, in points of the target:
        #   effect_of_1sd            one standard deviation more of the feature (not for the
        #                            COVID flag and year, which are read per unit: the
        #                            coefficient itself is the effect of the flag or of one year);
        #   effect_of_1pct_increase  a 1% higher value of a logged feature (coefficient x ln 1.01).
        table["effect_of_1sd"] = [np.nan if term == "const" or term in TERMS_READ_PER_UNIT
                                  else coefficient * fit_rows[term].std()
                                  for term, coefficient in zip(table["term"], table["coefficient"])]
        table["effect_of_1pct_increase"] = [coefficient * np.log(1.01) if term.startswith("log_") else np.nan
                                            for term, coefficient in zip(table["term"], table["coefficient"])]
        # The VIF of the fitted model next to each coefficient: above the threshold, the
        # coefficient of that feature cannot be separated from those of its near-duplicates.
        table["vif"] = table["term"].map(vif_table.set_index("feature")["vif_with_country_dummies"])
        table["n"] = int(plain_fit.nobs)
        table["r2"] = plain_fit.rsquared
        table["adj_r2"] = plain_fit.rsquared_adj
        table["breusch_pagan_p"] = breusch_pagan_p
        table["shapiro_wilk_p"] = shapiro_p
        table["durbin_watson"] = durbin_watson_statistic
        table["regions_clustered"] = fit_rows["geo"].nunique()
        table["reference_country"] = countries[0]   # the country whose dummy is left out
        coefficient_parts.append(table)

        diagnostics[specification] = {
            "fitted": plain_fit.fittedvalues.to_numpy(), "residuals": plain_fit.resid.to_numpy(),
            "breusch_pagan_statistic": float(breusch_pagan_statistic), "breusch_pagan_p": float(breusch_pagan_p),
            "shapiro_wilk_statistic": float(shapiro_statistic), "shapiro_wilk_p": float(shapiro_p),
            "durbin_watson": durbin_watson_statistic,
            "r2": float(plain_fit.rsquared), "adj_r2": float(plain_fit.rsquared_adj), "n": int(plain_fit.nobs),
            "n_country_dummies": int(sum(column.startswith("country_") for column in design.columns)),
        }
        print(f"  OLS {specification}: n = {int(plain_fit.nobs)}, R2 = {plain_fit.rsquared:.3f}, adj. R2 = "
              f"{plain_fit.rsquared_adj:.3f}, Breusch-Pagan LM = {breusch_pagan_statistic:.1f} (p = {breusch_pagan_p:.2g}), "
              f"Shapiro-Wilk W = {shapiro_statistic:.3f} (p = {shapiro_p:.2g}), Durbin-Watson = {durbin_watson_statistic:.2f}; "
              f"reference country {countries[0]}")
    return pd.concat(coefficient_parts, ignore_index=True), pd.concat(vif_parts, ignore_index=True), diagnostics


def lasso_coefficients(results: dict) -> pd.DataFrame:
    """Coefficients of the LASSO (features standardised, so sizes are comparable).

    Two fits per specification: the model of the comparison table (alpha by cross-validation)
    and, for comparison, the one with the alpha chosen on the validation year.
    """
    parts = []
    for specification, models in results.items():
        for entry in (models["lasso"], models["lasso"]["alternative"]):
            pipeline = entry["pipeline"]
            table = pd.DataFrame({
                "specification": specification, "tuned_by": entry["tuned_by"], "alpha": entry["parameters"]["alpha"],
                "term": transformed_feature_names(pipeline),
                "standardised_coefficient": pipeline.named_steps["model"].coef_,
            })
            table["label"] = table["term"].map(feature_label)
            table["survives"] = np.where(table["standardised_coefficient"] != 0, "yes", "no")
            table["test_rmse"] = entry["test"]["rmse"]
            parts.append(table)
    return pd.concat(parts, ignore_index=True)


def lasso_tuning_summary(lasso_table: pd.DataFrame) -> dict:
    """Per specification and tuning method: alpha, surviving features and test RMSE."""
    is_country = lasso_table["term"].str.startswith("country_")
    summary = {}
    for (specification, tuned_by), part in lasso_table[~is_country].groupby(["specification", "tuned_by"], sort=False):
        survivors = part[part["survives"] == "yes"]
        summary.setdefault(specification, {})["main" if tuned_by == TUNED_BY_CROSS_VALIDATION else "alternative"] = {
            "tuned_by": tuned_by, "alpha": float(part["alpha"].iloc[0]), "test_rmse": float(part["test_rmse"].iloc[0]),
            "numeric_features": len(part), "numeric_survivors": len(survivors),
            "digital_features": int(part["term"].isin(DIGITAL_FEATURES).sum()),
            "digital_survivors": int(survivors["term"].isin(DIGITAL_FEATURES).sum()),
        }
    return summary


# --------------------------------------------------------------------------- #
# Error analysis
# --------------------------------------------------------------------------- #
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
        if population < SMALL_POPULATION_THRESHOLD:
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
    on 2024-2025. Every row also gives the 95% bootstrap interval (regions resampled) of
    the RMSE difference to persistence on the same test rows."""
    def run(variant: str, specification: str, model_key: str, rows: pd.DataFrame, numeric_features: list[str],
            target_column: str = TARGET_COLUMN, lagged_target_column: str = LAGGED_TARGET_COLUMN,
            training_filter=None, test_filter=None) -> dict:
        usable = rows.dropna(subset=[target_column, lagged_target_column])
        training = usable[usable["year"] <= VALIDATION_YEAR]
        if training_filter is not None:
            training = training[training_filter(training)]
        test = usable[usable["year"].isin(TEST_YEARS)]
        if test_filter is not None:
            test = test[test_filter(test)]
        _, prediction = fit_and_predict(model_key, results[specification][model_key]["parameters"], numeric_features,
                                        CATEGORICAL_FEATURES, training, test, target_column)
        metrics = regression_metrics(test[target_column], prediction)
        persistence = regression_metrics(test[target_column], test[lagged_target_column])
        interval_low, interval_high = bootstrap_rmse_difference(
            test[target_column], prediction, test[lagged_target_column], test["geo"])
        return {"check": variant, "specification": specification, "model": MODEL_LABELS[model_key],
                "n_train": len(training), "n_test": len(test), "test_rmse": metrics["rmse"],
                "test_mae": metrics["mae"], "test_r2": metrics["r2"],
                "persistence_rmse_same_rows": persistence["rmse"],
                "rmse_minus_persistence": metrics["rmse"] - persistence["rmse"],
                "rmse_minus_persistence_ci95_low": interval_low, "rmse_minus_persistence_ci95_high": interval_high}

    # Pre-imputation version of the panel: imputed cells set back to missing.
    panel_with_gaps = panel.copy()
    imputed_lists = panel_with_gaps["imputed_features"].fillna("").str.split(";")
    for feature in STRUCTURAL_FEATURES:
        panel_with_gaps.loc[imputed_lists.map(lambda names: feature in names), feature] = np.nan

    check_rows = []
    for specification, numeric_features in SPECIFICATIONS.items():
        model_key = preferred_by_specification[specification]
        check_rows.append(run(CHECK_MAIN_RUN, specification, model_key, panel, numeric_features))
        # (0) the model of the main run, evaluated separately on reliable and on flagged test values.
        check_rows.append(run(CHECK_TEST_RELIABLE, specification, model_key, panel, numeric_features,
                              test_filter=lambda rows: rows["target_low_reliability"] == 0))
        check_rows.append(run(CHECK_TEST_FLAGGED, specification, model_key, panel, numeric_features,
                              test_filter=lambda rows: rows["target_low_reliability"] == 1))

        # (1) target 15-24 instead of 15-29; the autoregressive lag is then the 15-24 lag.
        features_15_24 = [ROBUSTNESS_LAGGED_TARGET_COLUMN if f == LAGGED_TARGET_COLUMN else f for f in numeric_features]
        check_rows.append(run("target 15-24 instead of 15-29", specification, model_key, panel, features_15_24,
                              target_column=ROBUSTNESS_TARGET_COLUMN, lagged_target_column=ROBUSTNESS_LAGGED_TARGET_COLUMN))
        # (2) without low-reliability target values (training and test).
        check_rows.append(run(CHECK_DROP_FLAGGED, specification, model_key,
                              panel[panel["target_low_reliability"] == 0], numeric_features))
        # (3) without the COVID target years in training.
        check_rows.append(run(f"drop COVID target years {COVID_YEARS_TEXT} from training", specification, model_key, panel,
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
    main_rmse = table[table["check"] == CHECK_MAIN_RUN].set_index("specification")["test_rmse"]
    table["rmse_change_vs_main"] = table["test_rmse"] - table["specification"].map(main_rmse)
    table["rmse_vs_persistence_pct"] = 100 * (table["test_rmse"] / table["persistence_rmse_same_rows"] - 1)
    table["significantly_better_than_persistence"] = np.where(table["rmse_minus_persistence_ci95_high"] < 0, "yes", "no")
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
    significantly_better = int(((comparison["specification"] != "baseline")
                                & (comparison["significantly_better_than_persistence"] == "yes")).sum())
    combinations = len(MODEL_KEYS) * len(SPECIFICATIONS)

    def versus_persistence(rmse: float) -> str:
        change = 100 * (rmse / persistence_rmse - 1)
        return f"{abs(change):.1f}% {'below' if change < 0 else 'above'} persistence"

    write_caption(
        "fig_06_stage1_model_comparison",
        f"Stage 1 model comparison on the test years {TEST_YEARS_TEXT}",
        f"""Bars show the test RMSE of each model after refitting on target years {FIT_YEARS_TEXT}; the vertical line is
        the persistence baseline (last year's value, RMSE {persistence_rmse:.2f} points). The country-mean
        baseline is far worse (RMSE {country_mean_rmse:.2f}) and is not drawn. {beating} of the {combinations} model and
        specification combinations have a lower test RMSE than persistence; for {significantly_better} of them the
        gain is statistically significant (the 95% bootstrap interval of the difference, with the test regions
        redrawn {BOOTSTRAP_REPETITIONS:,} times, lies entirely below zero). In the structural specification the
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
    heteroscedastic = structural["breusch_pagan_p"] < SIGNIFICANCE_LEVEL
    not_normal = structural["shapiro_wilk_p"] < SIGNIFICANCE_LEVEL
    durbin_watson_structural = structural["durbin_watson"]
    durbin_watson_autoregressive = diagnostics["autoregressive"]["durbin_watson"]
    low, high = DURBIN_WATSON_ACCEPTABLE
    structural_independent = low <= durbin_watson_structural <= high
    autoregressive_independent = low <= durbin_watson_autoregressive <= high
    if not structural_independent and autoregressive_independent:
        independence_sentence = ("The residuals of the structural model are therefore correlated from one year to the "
                                 "next within a region; adding the lagged target, the remedy for dependent "
                                 "observations, removes this.")
    elif structural_independent and autoregressive_independent:
        independence_sentence = "Neither specification shows relevant correlation between consecutive years."
    else:
        independence_sentence = ("Consecutive years of a region therefore have correlated residuals, which the "
                                 "standard errors clustered by region allow for.")
    write_caption(
        "fig_07_stage1_ols_diagnostics",
        f"Diagnostics of the structural linear regression (fitted on target years {FIT_YEARS_TEXT})",
        f"""The structural OLS explains {100 * structural['r2']:.1f}% of the variance in the fitting sample
        (n = {structural['n']:,}, {structural['n_country_dummies']} country dummies). The spread of the residuals is
        {residuals[upper_half].std():.2f} points for the upper half of the fitted values against
        {residuals[~upper_half].std():.2f} for the lower half, and the Breusch-Pagan test
        {'rejects' if heteroscedastic else 'does not reject'} constant variance (LM =
        {structural['breusch_pagan_statistic']:.1f}, p = {structural['breusch_pagan_p']:.2g}).
        {'The standard errors in tab_19 are therefore robust to it' if heteroscedastic else 'The standard errors in tab_19 are robust in any case'}
        and clustered by region, because the years of one region are not independent observations.
        The residuals have skewness {stats.skew(residuals):.2f} and excess kurtosis {stats.kurtosis(residuals):.2f};
        the Q-Q plot shows how far the tails depart from the normal line, and the Shapiro-Wilk test
        {'rejects' if not_normal else 'does not reject'} normal residuals (W = {structural['shapiro_wilk_statistic']:.3f},
        p = {structural['shapiro_wilk_p']:.2g}). Predictions do not depend on normal residuals, but the p-values of
        individual coefficients should be read with this in mind. The Durbin-Watson statistic, computed on the
        residuals ordered by region and year, is {durbin_watson_structural:.2f} for the structural and
        {durbin_watson_autoregressive:.2f} for the autoregressive specification (2 means that consecutive years are
        uncorrelated; {low} to {high} is the usual acceptable range). {independence_sentence}""",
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
        f"Decision tree of the structural specification (depth limited to {parameters['max_depth']})",
        f"""Tuning on the {VALIDATION_YEAR} validation year selected a maximum depth of {parameters['max_depth']} and at least
        {parameters['min_samples_leaf']} region-years per leaf, which gives a tree with {tree.get_n_leaves()} leaves.
        The tree is not grown in full and cut back afterwards: these two settings limit its size. It is a
        regression tree, so each leaf predicts the mean rate of the training region-years that fall into it.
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
        f"Permutation importance on the test set ({TEST_YEARS_TEXT})",
        f"""Each bar shows how much the test RMSE rises when one feature is shuffled across regions
        ({PERMUTATION_REPEATS} repetitions, lines show one standard deviation). In the structural specification
        ({in_sentence(MODEL_LABELS[preferred_by_specification['structural']])}) the most important features are
        {join_names([f"{in_sentence(row.label)} (+{row.rmse_increase:.2f})" for row in structural.head(3).itertuples()])}.
        The most important digital-adoption feature is {in_sentence(best_digital['label'])}, ranked
        {int(best_digital['rank'])} of {len(structural)} with an RMSE increase of {best_digital['rmse_increase']:.2f}
        points; the {len(DIGITAL_FEATURES)} digital features together account for
        {100 * digital['rmse_increase'].clip(lower=0).sum() / structural['rmse_increase'].clip(lower=0).sum():.1f}% of
        the summed importance. In the autoregressive specification
        ({in_sentence(MODEL_LABELS[preferred_by_specification['autoregressive']])}) the leading features are
        {join_names([f"{in_sentence(row.label)} (+{row.rmse_increase:.2f})" for row in autoregressive.head(3).itertuples()])}.
        Correlated features share importance, so a low bar does not prove that a feature is irrelevant, and
        importance is not a causal effect.""",
    )


def figure_partial_dependence(rows: dict, results: dict, preferred_by_specification: dict,
                              importance: pd.DataFrame) -> None:
    """fig_10: partial dependence of the prediction on GDP per inhabitant and tertiary attainment.

    The vertical axis spans one test RMSE above and below the average prediction, so that the
    size of a response can be read against the typical error of the model. With an automatic
    axis a response of half a point fills the whole panel and looks like a strong effect.
    """
    fit_rows = rows["train_validation"]
    panels = [("log_gdp_pps_per_inhabitant_lag1", "GDP per inhabitant in t-1 (PPS, log scale)", True),
              ("tertiary_attainment_25_64_lag1", "Tertiary attainment 25-64 in t-1 (%)", False)]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    ranges, plotted_values = {}, []
    for axis, (feature, axis_label, is_log) in zip(axes, panels):
        for specification, color in (("structural", COLOR_BLUE), ("autoregressive", COLOR_ORANGE)):
            model_key = preferred_by_specification[specification]
            feature_columns = SPECIFICATIONS[specification] + CATEGORICAL_FEATURES
            dependence = partial_dependence(results[specification][model_key]["pipeline"], fit_rows[feature_columns],
                                            features=[feature], kind="average", percentiles=PARTIAL_DEPENDENCE_PERCENTILES,
                                            grid_resolution=PARTIAL_DEPENDENCE_GRID_POINTS)
            grid = np.exp(dependence["grid_values"][0]) if is_log else dependence["grid_values"][0]
            axis.plot(grid, dependence["average"][0], color=color, linewidth=2,
                      label=f"{specification}: {MODEL_LABELS[model_key]}")
            ranges[(feature, specification)] = (dependence["average"][0].max() - dependence["average"][0].min(),
                                                dependence["average"][0][-1] - dependence["average"][0][0])
            plotted_values.append(dependence["average"][0])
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
    typical_error = max(results[specification][preferred_by_specification[specification]]["test"]["rmse"]
                        for specification in SPECIFICATIONS)
    centre = float(np.mean(np.concatenate(plotted_values)))
    axes[0].set_ylim(centre - typical_error, centre + typical_error)
    axes[0].set_ylabel("Average predicted youth unemployment rate (%)")
    axes[0].set_title("GDP per inhabitant")
    axes[1].set_title("Tertiary attainment")
    axes[1].legend(loc="upper right")
    axes[0].text(0.02, 0.96, f"vertical axis: average prediction ± one test RMSE ({typical_error:.1f} points)",
                 transform=axes[0].transAxes, fontsize=8, color=COLOR_TEXT_MUTED, va="top")
    figure.tight_layout()
    save_figure(figure, "fig_10_stage1_partial_dependence")

    def describe(feature: str, specification: str) -> str:
        spread, end_minus_start = ranges[(feature, specification)]
        direction = "lower" if end_minus_start < 0 else "higher"
        return f"{spread:.2f} points ({direction} at the high end of the range)"

    structural_importance = importance[importance["specification"] == "structural"].set_index("feature")

    def rank_text(feature: str) -> str:
        return (f"{in_sentence(feature_label(feature))} ranks {int(structural_importance.loc[feature, 'rank'])} "
                f"of {len(structural_importance)}")

    write_caption(
        "fig_10_stage1_partial_dependence",
        "Partial dependence of the prediction on GDP per inhabitant and tertiary attainment",
        f"""Each line shows the average prediction when one feature is varied over its {PERCENTILES_TEXT} and
        all other features keep their observed values (ticks on the horizontal axis mark the deciles). In the
        structural model the average prediction varies by {describe('log_gdp_pps_per_inhabitant_lag1', 'structural')}
        across the GDP range and by {describe('tertiary_attainment_25_64_lag1', 'structural')} across the range of
        tertiary attainment. In the autoregressive model the corresponding ranges are
        {describe('log_gdp_pps_per_inhabitant_lag1', 'autoregressive')} and
        {describe('tertiary_attainment_25_64_lag1', 'autoregressive')}. The vertical axis spans one test RMSE
        ({typical_error:.1f} points) above and below the average prediction, so both responses are small against the
        typical error of the model. This agrees with the permutation importance (tab_22), where
        {rank_text('log_gdp_pps_per_inhabitant_lag1')} and {rank_text('tertiary_attainment_25_64_lag1')} in the
        structural specification. These are the model's average responses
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
# Steps of the analysis (called in this order by main)
# --------------------------------------------------------------------------- #
def split_sample(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The modelling sample (rows with a lagged target) and its temporal split."""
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
    return sample, rows


def choose_preferred_models(results: dict, comparison: pd.DataFrame, baselines: dict) -> tuple[dict, dict, dict, list[str]]:
    """Apply the selection rule: lowest test RMSE, interpretability as the tiebreaker.

    First within each specification (select_preferred_model). If the preferred models of
    the two specifications are still tied (RMSE within the tolerance), the more
    interpretable one wins; if they are the same model family, the one with the lower
    GroupKFold RMSE wins (it generalises better to regions it has not seen).

    Two facts are reported next to the choice as supporting evidence, without deciding it:
    whether the gain over persistence is statistically significant (bootstrap interval
    below zero), and whether the validation year would have picked the same model. The
    second matters because the rule compares models on the test years.

    Returns (preferred model per specification, tied models per specification, the overall
    preferred model with the sentence that states why, the list of facts behind it).
    """
    preferred_by_specification, tied_by_specification = {}, {}
    for specification, models in results.items():
        preferred_by_specification[specification], tied_by_specification[specification] = select_preferred_model(
            {key: models[key]["test"]["rmse"] for key in MODEL_KEYS}, TIE_TOLERANCE)
        print(f"  {specification}: preferred = {MODEL_LABELS[preferred_by_specification[specification]]} "
              f"(test RMSE {models[preferred_by_specification[specification]]['test']['rmse']:.3f}); models within "
              f"{TIE_TOLERANCE} points of the best: {[MODEL_LABELS[key] for key in tied_by_specification[specification]]}")

    rmse_of = {spec: results[spec][preferred_by_specification[spec]]["test"]["rmse"] for spec in SPECIFICATIONS}
    comparison_lookup = comparison.set_index(["specification", "model"])
    candidate_facts = {}
    for spec in SPECIFICATIONS:
        key = preferred_by_specification[spec]
        comparison_row = comparison_lookup.loc[(spec, MODEL_LABELS[key])]
        candidate_facts[spec] = {
            "interpretability_rank": MODEL_KEYS.index(key),
            "group_kfold_rmse": results[spec][key]["group_kfold"]["rmse"],
            "significantly_better_than_persistence": comparison_row["significantly_better_than_persistence"] == "yes",
            "interval": (f"{comparison_row['rmse_minus_persistence_ci95_low']:+.2f} to "
                         f"{comparison_row['rmse_minus_persistence_ci95_high']:+.2f}"),
        }
    best_rmse = min(rmse_of.values())
    tied_specifications = [spec for spec in SPECIFICATIONS if rmse_of[spec] - best_rmse <= TIE_TOLERANCE]
    overall_specification = min(tied_specifications, key=lambda spec: (
        candidate_facts[spec]["interpretability_rank"], candidate_facts[spec]["group_kfold_rmse"]))
    preferred = {"specification": overall_specification, "model": preferred_by_specification[overall_specification]}

    # Would the validation year have picked the same model? (lowest validation RMSE of all ten)
    validation_rmse = {(spec, key): results[spec][key]["validation_rmse"] for spec in SPECIFICATIONS for key in MODEL_KEYS}
    lowest_on_validation = min(validation_rmse, key=validation_rmse.get)
    preferred["same_choice_on_validation"] = lowest_on_validation == (overall_specification, preferred["model"])
    if preferred["same_choice_on_validation"]:
        validation_sentence = (f"The same model also has the lowest error on the {VALIDATION_YEAR} validation year "
                               f"({validation_rmse[lowest_on_validation]:.2f} points), so the choice does not depend "
                               "on the test years.")
    else:
        validation_sentence = (f"On the {VALIDATION_YEAR} validation year the lowest error belongs to "
                               f"{in_sentence(MODEL_LABELS[lowest_on_validation[1]])} in the {lowest_on_validation[0]} "
                               f"specification ({validation_rmse[lowest_on_validation]:.2f} points), so the choice "
                               "depends on which years the models are compared on.")

    selection_reasons = [
        "test RMSE: " + ", ".join(f"{spec} {rmse_of[spec]:.3f}" for spec in SPECIFICATIONS)
        + (f" (tied within {TIE_TOLERANCE} points)" if len(tied_specifications) > 1 else ""),
        "interpretability: " + ", ".join(f"{spec} = {MODEL_LABELS[preferred_by_specification[spec]]}" for spec in SPECIFICATIONS),
        "GroupKFold RMSE on unseen regions: "
        + ", ".join(f"{spec} {candidate_facts[spec]['group_kfold_rmse']:.3f}" for spec in SPECIFICATIONS),
        "supporting evidence, gain over persistence significant (95% bootstrap interval of the RMSE difference): "
        + ", ".join(f"{spec} {'yes' if candidate_facts[spec]['significantly_better_than_persistence'] else 'no'} "
                    f"({candidate_facts[spec]['interval']})" for spec in SPECIFICATIONS),
        f"supporting evidence, lowest {VALIDATION_YEAR} validation RMSE of all models: "
        f"{MODEL_LABELS[lowest_on_validation[1]]}, {lowest_on_validation[0]} ({validation_rmse[lowest_on_validation]:.3f})",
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
            why = ("it predicts regions it has not seen better (GroupKFold RMSE "
                   f"{chosen_facts['group_kfold_rmse']:.2f} against {other_facts['group_kfold_rmse']:.2f})")
        selection_sentence = (
            f"The best models of the two specifications are tied on test RMSE ({rmse_of['structural']:.2f} structural, "
            f"{rmse_of['autoregressive']:.2f} autoregressive, within the tolerance of {TIE_TOLERANCE} points). "
            f"The preferred model is {preferred_name} because {why}.")
        # Supporting evidence: is the gain over persistence significant for the chosen model, and for the other?
        if chosen_facts["significantly_better_than_persistence"]:
            selection_sentence += (f" Its gain over persistence is statistically significant (95% bootstrap interval "
                                   f"of the RMSE difference {chosen_facts['interval']})")
            selection_sentence += (f"; for the {other} version the interval includes zero ({other_facts['interval']})."
                                   if not other_facts["significantly_better_than_persistence"] else
                                   f", as is that of the {other} version ({other_facts['interval']}).")
        else:
            selection_sentence += (" Its gain over persistence is not statistically significant (95% bootstrap "
                                   f"interval of the RMSE difference {chosen_facts['interval']}).")
    selection_sentence += " " + validation_sentence
    preferred["selection_sentence"] = selection_sentence
    print(f"  overall preferred model: {MODEL_LABELS[preferred['model']]}, {preferred['specification']} specification "
          f"(test RMSE {rmse_of[overall_specification]:.3f} vs persistence {baselines['persistence']['test']['rmse']:.3f})")
    for reason in selection_reasons:
        print(f"    - {reason}")
    print(f"  {selection_sentence}")
    return preferred_by_specification, tied_by_specification, preferred, selection_reasons


def report_linear_models(rows: dict, results: dict) -> dict:
    """OLS coefficients, VIF and diagnostics; LASSO coefficients under both tuning methods."""
    ols_coefficients, vif_table, diagnostics = interpret_ols(rows, results)
    structural_coefficients = ols_coefficients[ols_coefficients["specification"] == "structural"]
    print(structural_coefficients[["label", "coefficient", "clustered_se", "p_value", "effect_of_1sd"]].round(3).to_string(index=False))
    save_table(ols_coefficients, "tab_19_stage1_ols_coefficients", float_format="%.4f")
    print("\n  VIF, structural specification:")
    print(vif_table[vif_table["specification"] == "structural"][["label", "vif_numeric_features", "vif_with_country_dummies"]]
          .sort_values("vif_with_country_dummies", ascending=False).round(1).to_string(index=False))
    save_table(vif_table, "tab_20_stage1_ols_vif", float_format="%.2f")
    figure_ols_diagnostics(diagnostics)

    lasso_table = lasso_coefficients(results)
    save_table(lasso_table, "tab_21_stage1_lasso_coefficients", float_format="%.4f")
    lasso_summary = lasso_tuning_summary(lasso_table)
    for specification, by_tuning in lasso_summary.items():
        for entry in by_tuning.values():
            print(f"  LASSO {specification}, alpha {entry['alpha']:.4g} ({entry['tuned_by']}): "
                  f"{entry['numeric_survivors']} of {entry['numeric_features']} numeric features survive, "
                  f"{entry['digital_survivors']} of {entry['digital_features']} digital ones; test RMSE {entry['test_rmse']:.3f}")
    return lasso_summary


def permutation_importance_table(rows: dict, results: dict, preferred_by_specification: dict) -> pd.DataFrame:
    """Permutation importance on the test set for the preferred model of each specification."""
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
        })
        table = rank_by_importance(table)
        importance_parts.append(table)
        print(f"  {specification} ({MODEL_LABELS[model_key]}):")
        print(table.head(10)[["rank", "label", "group", "rmse_increase", "rmse_increase_sd"]].round(3).to_string(index=False))
    importance_table = pd.concat(importance_parts, ignore_index=True)
    save_table(importance_table, "tab_22_stage1_permutation_importance")
    return importance_table


def residual_summary(test_rows: pd.DataFrame, group_column: str) -> pd.DataFrame:
    """Size and direction of the test residuals within each group of 'group_column'."""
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


def analyse_errors(rows: dict, results: dict, baselines: dict, preferred: dict, preferred_by_specification: dict,
                   panel: pd.DataFrame) -> dict:
    """Error analysis of the preferred model on the test set: both error directions, residuals
    by country and by GDP tercile, the ten largest errors and the predicted-vs-actual figure."""
    test_rows = rows["test"].copy()
    test_rows["predicted"] = results[preferred["specification"]][preferred["model"]]["test_prediction"]
    test_rows["residual"] = test_rows[TARGET_COLUMN] - test_rows["predicted"]   # > 0: under-prediction
    high_need_threshold = float(test_rows[TARGET_COLUMN].quantile(HIGH_NEED_QUANTILE))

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

    residuals_by_country = residual_summary(test_rows, "country").sort_values("rmse", ascending=False)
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
    residuals_by_gdp = residual_summary(test_rows, "gdp_tercile")
    print("\n  Residuals by tercile of GDP per inhabitant (t-1):")
    print(residuals_by_gdp.round(2).to_string(index=False))
    save_table(residuals_by_gdp, "tab_25_stage1_residuals_by_gdp_tercile")

    largest_errors = describe_largest_errors(test_rows, panel)
    print("\n  Ten largest test errors:")
    with pd.option_context("display.width", 250, "display.max_colwidth", 95):
        print(largest_errors.drop(columns=["country", "previous_year"]).round(1).to_string(index=False))
    save_table(largest_errors, "tab_26_stage1_ten_largest_errors", float_format="%.2f")
    figure_predicted_vs_actual(test_rows, preferred, largest_errors)

    # Did the direction of travel change between the fitting years and the test years?
    fit_rows = rows["train_validation"]
    mean_change_fit_years = float((fit_rows[TARGET_COLUMN] - fit_rows[LAGGED_TARGET_COLUMN]).mean())
    mean_change_test_years = float((test_rows[TARGET_COLUMN] - test_rows[LAGGED_TARGET_COLUMN]).mean())
    print(f"\n  Mean year-on-year change of the target: {mean_change_fit_years:+.2f} points in the fitting years "
          f"{fit_rows['year'].min()}-{fit_rows['year'].max()}, {mean_change_test_years:+.2f} in the test years")
    caption_predicted_vs_actual(
        test_rows, error_direction, preferred_label, high_need_threshold, residuals_by_country, residuals_by_gdp,
        largest_errors, mean_change_fit_years, mean_change_test_years)
    return {"test_rows": test_rows, "error_direction": error_direction,
            "mean_change_fit_years": mean_change_fit_years, "mean_change_test_years": mean_change_test_years}


def caption_predicted_vs_actual(test_rows: pd.DataFrame, error_direction: pd.DataFrame, preferred_label: str,
                                high_need_threshold: float, residuals_by_country: pd.DataFrame,
                                residuals_by_gdp: pd.DataFrame, largest_errors: pd.DataFrame,
                                mean_change_fit_years: float, mean_change_test_years: float) -> None:
    """Caption of fig_11, written from the error-analysis tables."""
    main_row = error_direction[error_direction["model"] == preferred_label].iloc[0]
    persistence_row = error_direction[error_direction["model"] == MODEL_LABELS["persistence"]].iloc[0]
    trend_change = mean_change_test_years - mean_change_fit_years
    if main_row["mean_error_bias"] > NOTABLE_DIFFERENCE_POINTS and trend_change > NOTABLE_DIFFERENCE_POINTS:
        drift_sentence = ("The model was fitted on years in which the rate was falling and it carries that decline "
                          "into the test years, when the fall had stopped, which is why it predicts too low on average.")
    elif main_row["mean_error_bias"] < -NOTABLE_DIFFERENCE_POINTS and trend_change < -NOTABLE_DIFFERENCE_POINTS:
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
    high_need_n = int(main_row["high_need_region_years"])
    high_need_line = lowest_rate_in_high_need_group(high_need_threshold)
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
        {int(main_row[LARGE_UNDER_COLUMN])} under-predictions and
        {int(main_row[LARGE_OVER_COLUMN])} over-predictions exceed {LARGE_ERROR_THRESHOLD:.0f} points
        (persistence: {int(persistence_row[LARGE_UNDER_COLUMN])} and
        {int(persistence_row[LARGE_OVER_COLUMN])}). For the quarter of region-years with the highest
        actual rates (at least {high_need_line:.1f}%), the RMSE is {main_row['rmse_high_need_regions']:.2f}
        points against {main_row['rmse_other_regions']:.2f} elsewhere. With a fixed line at the cut-off of
        that quarter ({main_row['high_need_threshold_pct']:.3f}%) the model places {int(main_row['high_need_correctly_flagged'])} of these {high_need_n} above the line,
        misses {int(main_row['high_need_missed'])} and raises {int(main_row['false_alarms'])} false alarms
        (persistence: {int(persistence_row['high_need_correctly_flagged'])},
        {int(persistence_row['high_need_missed'])} and {int(persistence_row['false_alarms'])}). As a confusion
        matrix this is a recall of {main_row['recall_pct']:.0f}% and a precision of {main_row['precision_pct']:.0f}%
        for the model against {persistence_row['recall_pct']:.0f}% and {persistence_row['precision_pct']:.0f}% for
        persistence; a model that predicts too low on average flags fewer regions at a fixed line. Ranking is a separate question: of the
        {high_need_n} highest predictions, {int(main_row['high_need_among_top_predictions'])} are high-need
        region-years for the model and {int(persistence_row['high_need_among_top_predictions'])} for persistence.
        By country the error is largest in {worst_country['country_name']} (RMSE {worst_country['rmse']:.2f} on
        {int(worst_country['region_years'])} region-years); by income it is smallest in the
        {best_gdp['gdp_tercile'].split(' (')[0]} GDP tercile (RMSE {best_gdp['rmse']:.2f}). Among the ten largest
        errors (labelled: the five largest), the attributes found most often are
        {join_names([f"{reason} ({count})" for reason, count in reason_counts.head(3).items()])}; see tab_26.""",
    )


def save_test_predictions(rows: dict, results: dict, baselines: dict, test_rows: pd.DataFrame) -> None:
    """Test predictions of every model, for the residual map (06) and for auditing."""
    predictions = rows["test"][["geo", "region_name", "country", "year", TARGET_COLUMN, "target_low_reliability"]].copy()
    predictions["baseline_persistence"] = baselines["persistence"]["test_prediction"]
    predictions["baseline_country_mean"] = baselines["country_mean"]["test_prediction"]
    for specification, models in results.items():
        for key in MODEL_KEYS:
            predictions[f"{specification}_{key}"] = models[key]["test_prediction"]
    predictions["preferred_prediction"] = test_rows["predicted"].to_numpy()
    predictions["preferred_residual"] = test_rows["residual"].to_numpy()
    save_table(predictions, "tab_28_stage1_test_predictions")


def reliability_split(robustness: pd.DataFrame, specification: str) -> dict:
    """RMSE difference to persistence of the main-run model on reliable and on flagged test values."""
    part = robustness[robustness["specification"] == specification].set_index("check")
    return {name: {"n_test": int(part.loc[check, "n_test"]),
                   "rmse_minus_persistence": float(part.loc[check, "rmse_minus_persistence"]),
                   "ci95_low": float(part.loc[check, "rmse_minus_persistence_ci95_low"]),
                   "ci95_high": float(part.loc[check, "rmse_minus_persistence_ci95_high"])}
            for name, check in (("all_test_rows", CHECK_MAIN_RUN), ("without_low_reliability_flag", CHECK_TEST_RELIABLE),
                                ("with_low_reliability_flag", CHECK_TEST_FLAGGED))}


def indicator_group_table(rows: dict, results: dict, baselines: dict, model_key: str) -> pd.DataFrame:
    """The research question group by group: how do the levels of each group of indicators predict the target?

    Four views per group:
      alone      a model that sees only the indicators of this group: no other indicator, no
                 country, no year, fitted and tested on the rows of the main comparison. Its
                 error says how well the group predicts next year's rate of regions it knows;
      held out   the same test rows, but every region is predicted by a model that was fitted
                 without that region (regions_held_out_prediction, 5 folds of regions). A forest
                 that has seen a region in earlier years can recognise it by indicators that
                 hardly change, such as population and density, and repeat its earlier rate.
                 With the region held out it cannot, so this view says what the LEVELS of the
                 indicators tell about a region. Same rows as 'alone', so the two compare;
      direction  the range of the correlations of its indicators with the target, and how many
                 are negative (a higher value goes with lower youth unemployment);
      without    the structural specification with this group left out. The rise in error says
                 what the group adds to the others; a group can predict well alone and still add
                 nothing, if the other indicators carry the same information.
    The 'alone' view is given for the preferred structural model with its tuned settings (no
    re-tuning) and for a linear regression, which is the easier one to explain.
    """
    fit_rows, test_rows = rows["train_validation"], rows["test"]
    actual = test_rows[TARGET_COLUMN]
    parameters = results["structural"][model_key]["parameters"]
    full_rmse = results["structural"][model_key]["test"]["rmse"]
    fit_and_test_rows = pd.concat([fit_rows, test_rows])

    def error_alone(features: list[str], key: str) -> dict:
        _, prediction = fit_and_predict(key, parameters if key == model_key else {}, features, [],
                                        fit_rows, test_rows, TARGET_COLUMN)
        return regression_metrics(actual, prediction)

    def error_with_regions_held_out(features: list[str], categorical: list[str]) -> dict:
        prediction = regions_held_out_prediction(model_key, parameters, features, categorical,
                                                 fit_rows, test_rows, TARGET_COLUMN)
        return regression_metrics(actual, prediction)

    table_rows = []
    for group, features in [*INDICATOR_GROUPS.items(), ("all four groups together", STRUCTURAL_FEATURES)]:
        preferred, linear = error_alone(features, model_key), error_alone(features, "ols")
        held_out = error_with_regions_held_out(features, [])
        correlations = fit_and_test_rows[features].corrwith(fit_and_test_rows[TARGET_COLUMN])
        row = {"indicator_group": group, "indicators": len(features),
               "alone_test_rmse": preferred["rmse"], "alone_test_r2": preferred["r2"],
               "alone_linear_test_rmse": linear["rmse"], "alone_linear_test_r2": linear["r2"],
               "alone_regions_held_out_rmse": held_out["rmse"], "alone_regions_held_out_r2": held_out["r2"],
               "correlation_with_target_min": correlations.min(), "correlation_with_target_max": correlations.max(),
               "indicators_with_negative_correlation": int((correlations < 0).sum())}
        if group in INDICATOR_GROUPS:
            remaining = [feature for feature in SPECIFICATIONS["structural"] if feature not in features]
            _, prediction = fit_and_predict(model_key, parameters, remaining, CATEGORICAL_FEATURES,
                                            fit_rows, test_rows, TARGET_COLUMN)
            without_rmse = regression_metrics(actual, prediction)["rmse"]
            row.update({"without_group_test_rmse": without_rmse, "rmse_rise_without_group": without_rmse - full_rmse})
        table_rows.append(row)
    table = pd.DataFrame(table_rows)
    table.insert(2, "model", MODEL_LABELS[model_key])
    table["full_structural_test_rmse"] = full_rmse
    full_held_out = error_with_regions_held_out(SPECIFICATIONS["structural"], CATEGORICAL_FEATURES)
    table["full_structural_regions_held_out_rmse"] = full_held_out["rmse"]
    table["full_structural_regions_held_out_r2"] = full_held_out["r2"]
    table["persistence_test_rmse"] = baselines["persistence"]["test"]["rmse"]
    table["country_mean_test_rmse"] = baselines["country_mean"]["test"]["rmse"]
    return table


def hyperparameter_table(results: dict) -> pd.DataFrame:
    """tab_18: the tuned values of every model, how they were chosen and the validation RMSE."""
    return pd.DataFrame([
        {"specification": specification, "model": MODEL_LABELS[key], "grid_points": models[key]["grid_points"],
         "tuned_parameters": json.dumps(models[key]["parameters"]) if models[key]["parameters"] else "none (no hyperparameter)",
         "tuned_by": models[key]["tuned_by"] if models[key]["parameters"] else "not applicable",
         VALIDATION_RMSE_COLUMN: models[key]["validation_rmse"]}
        for specification, models in results.items() for key in MODEL_KEYS])


def build_summary(sample: pd.DataFrame, rows: dict, baselines: dict, results: dict, preferred: dict,
                  preferred_by_specification: dict, tied_by_specification: dict, selection_reasons: list[str],
                  lasso_summary: dict, robustness: pd.DataFrame, errors: dict) -> dict:
    """The headline numbers of Stage 1, saved as stage1_summary.json for the later scripts."""
    persistence_rmse = baselines["persistence"]["test"]["rmse"]
    preferred_entry = results[preferred["specification"]][preferred["model"]]
    return {
        "sample_rows": len(sample), "train_rows": len(rows["train"]), "validation_rows": len(rows["validation"]),
        "test_rows": len(rows["test"]), "tie_tolerance_points": TIE_TOLERANCE, "forest_trees": FOREST_TREES,
        "persistence_test_rmse": persistence_rmse,
        "country_mean_test_rmse": baselines["country_mean"]["test"]["rmse"],
        "preferred_overall": {"specification": preferred["specification"], "model": preferred["model"],
                              "model_label": MODEL_LABELS[preferred["model"]],
                              "test": preferred_entry["test"], "parameters": preferred_entry["parameters"],
                              "same_choice_on_validation": bool(preferred["same_choice_on_validation"]),
                              "reliability_split": reliability_split(robustness, preferred["specification"])},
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
        "lasso_tuning": lasso_summary,
        "preferred_overall_selection_reasons": selection_reasons,
        "preferred_overall_selection_sentence": preferred["selection_sentence"],
        "mean_yearly_change_fit_years": errors["mean_change_fit_years"],
        "mean_yearly_change_test_years": errors["mean_change_test_years"],
        "error_direction": errors["error_direction"].set_index("model").to_dict(orient="index"),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    """Run Stage 1 from the panel to the tables, figures and summary: sample and split, baselines,
    the five models in both specifications, preferred model, interpretation of the linear
    models, permutation importance, error analysis and robustness checks."""
    panel = pd.read_csv(require_file(PROCESSED_DATA_DIR / "panel_stage1.csv", "02_build_panel.py"))
    assert panel[STRUCTURAL_FEATURES].isna().sum().sum() == 0, "structural features must be complete after imputation"
    assert not panel.duplicated(["geo", "year"]).any(), "the panel must hold one row per region and year"

    print_section("SAMPLE AND SPLITS")
    sample, rows = split_sample(panel)

    print_section("BASELINES")
    baselines = evaluate_baselines(rows)

    print_section(f"FIVE MODELS x TWO SPECIFICATIONS (tuned without the test years, tested on {TEST_YEARS[0]}-{TEST_YEARS[-1]})")
    results = {specification: fit_and_evaluate(rows, specification, numeric_features)
               for specification, numeric_features in SPECIFICATIONS.items()}

    comparison = comparison_table(baselines, results, rows["test"])
    print_section("TABLE: MODEL COMPARISON")
    with pd.option_context("display.width", 250):
        print(comparison.round(3).to_string(index=False))
    # Six decimals in the three tables that other scripts quote from: a value stored with three
    # decimals and quoted with two can be rounded twice (2.7848 -> 2.785 -> 2.79).
    save_table(comparison, "tab_17_stage1_model_comparison", float_format="%.6f")

    save_table(hyperparameter_table(results), "tab_18_stage1_hyperparameters")

    print_section("PREFERRED MODEL")
    preferred_by_specification, tied_by_specification, preferred, selection_reasons = choose_preferred_models(
        results, comparison, baselines)
    figure_model_comparison(comparison, baselines, preferred)

    print_section("LINEAR MODELS: OLS COEFFICIENTS (ERRORS CLUSTERED BY REGION), VIF, LASSO")
    lasso_summary = report_linear_models(rows, results)
    figure_decision_tree(results)

    print_section("PERMUTATION IMPORTANCE ON THE TEST SET")
    importance_table = permutation_importance_table(rows, results, preferred_by_specification)
    figure_permutation_importance(importance_table, preferred_by_specification)
    figure_partial_dependence(rows, results, preferred_by_specification, importance_table)

    print_section(f"ERROR ANALYSIS, PREFERRED MODEL ({MODEL_LABELS[preferred['model']]}, {preferred['specification']})")
    errors = analyse_errors(rows, results, baselines, preferred, preferred_by_specification, panel)
    save_test_predictions(rows, results, baselines, errors["test_rows"])

    print_section("ROBUSTNESS CHECKS (preferred model of each specification, hyperparameters of the main run)")
    robustness = robustness_checks(panel, results, preferred_by_specification)
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(robustness.round(3).to_string(index=False))
    save_table(robustness, "tab_27_stage1_robustness", float_format="%.6f")

    print_section("THE RESEARCH QUESTION GROUP BY GROUP (each group alone, its direction, and the model without it)")
    indicator_groups = indicator_group_table(rows, results, baselines, preferred_by_specification["structural"])
    with pd.option_context("display.width", 250):
        print(indicator_groups.round(3).to_string(index=False))
    save_table(indicator_groups, "tab_35_stage1_indicator_groups", float_format="%.6f")

    print_section("SUMMARY OF STAGE 1")
    summary = build_summary(sample, rows, baselines, results, preferred, preferred_by_specification,
                            tied_by_specification, selection_reasons, lasso_summary, robustness, errors)
    persistence_rmse = summary["persistence_test_rmse"]
    write_summary("stage1_summary", summary)
    for specification, entry in summary["preferred_by_specification"].items():
        print(f"  {specification:14s}: {entry['model_label']}, test RMSE {entry['test']['rmse']:.3f} "
              f"({entry['test_rmse_vs_persistence_pct']:+.1f}% vs persistence), MAE {entry['test']['mae']:.3f}, "
              f"R2 {entry['test']['r2']:.3f}; GroupKFold RMSE {entry['group_kfold']['rmse']:.3f}")
    print(f"  persistence baseline: test RMSE {persistence_rmse:.3f}; country-mean baseline: "
          f"{summary['country_mean_test_rmse']:.3f}")
    print(f"  preferred overall: {summary['preferred_overall']['model_label']} ({preferred['specification']})")
    for label, entry in summary["error_direction"].items():
        print(f"    {label}: mean error {entry['mean_error_bias']:+.2f}, under-predicted {entry['under_predicted_pct']:.0f}%, "
              f"under by >{LARGE_ERROR_THRESHOLD:g} points {entry[LARGE_UNDER_COLUMN]}, "
              f"over by >{LARGE_ERROR_THRESHOLD:g} points {entry[LARGE_OVER_COLUMN]}, "
              f"high-need flagged {entry['high_need_correctly_flagged']}/{entry['high_need_region_years']} at the fixed line, "
              f"{entry['high_need_among_top_predictions']}/{entry['high_need_region_years']} among the top predictions, "
              f"false alarms {entry['false_alarms']}, recall {entry['recall_pct']:.0f}%, precision {entry['precision_pct']:.0f}%")
    print("  saved outputs/summaries/stage1_summary.json")


if __name__ == "__main__":
    main()
