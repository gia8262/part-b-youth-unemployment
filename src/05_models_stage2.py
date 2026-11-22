"""Step 5: Stage 2 models. Does adding enterprise AI adoption and digital labour demand
improve the prediction? Plus the forward prediction for 2026.

Reads
    data/processed/panel_stage2.csv                 target years 2024-2025, features 2023-2024
    data/processed/panel_stage2_forecast_2026.csv   2025 features of all 244 regions
    data/processed/panel_stage1.csv                 only for the cross-check forecast
    outputs/tables/stage1_summary.json              preferred Stage 1 model and its parameters

Design
    Sample          region-years with a target and a lagged target (same rule as Stage 1).
    Split           train on target year 2024, test on 2025. GroupKFold (5 folds by region)
                    on the pooled 2024-2025 rows measures generalisation to unseen regions.
    Tuning          there is no validation year, so hyperparameters are chosen by GroupKFold
                    inside the 2024 training rows. The 2025 test rows are never used.
    Feature sets    without AI/OJA   the Stage 1 features (lag-1) and country
                    with AI/OJA      the same plus ai_ent_share and the ICT-specialist share
                                     of online job ads; tree models also get ai_granularity
                                     (NUTS2 / NUTS1 / national)
                    Year and the COVID flag are left out: both are constant in a one-year
                    training sample.
    Comparison      every model is fitted with and without the two features on exactly the
                    same rows; the difference in test RMSE gets a bootstrap interval.
    Forecast        the preferred Stage 2 model is refitted on both years (2024-2025) and
                    applied to the 2025 features to predict 2026 for every region.

Writes (outputs/tables/)
    tab_29_stage2_model_comparison          with vs without AI and OJA features
    tab_30_stage2_hyperparameters
    tab_31_stage2_permutation_importance    where AI and OJA rank on the 2025 test set
    tab_32_stage2_sensitivity_without_country
    tab_33_stage2_error_direction
    tab_34_forecast_2026_by_region          the stakeholder-facing prediction (CSV and Markdown)
    stage2_summary.json

Writes (outputs/figures/)
    fig_12_stage2_with_vs_without_ai, fig_13_stage2_partial_dependence_ai_oja, captions

Run from the repository root:  python src/05_models_stage2.py   (about 5 minutes)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence, permutation_importance

from modelling import (
    LINEAR_MODELS,
    MODEL_KEYS,
    MODEL_LABELS,
    STAGE2_PARAMETER_GRIDS,
    baseline_group_kfold_metrics,
    bootstrap_rmse_difference,
    build_pipeline,
    country_mean_prediction,
    group_kfold_metrics,
    persistence_prediction,
    regression_metrics,
    tune_with_group_kfold,
)
from utils import (
    AI_GRANULARITY_COLUMN,
    COLOR_BLUE,
    COLOR_ORANGE,
    COLOR_TEXT,
    COLOR_TEXT_MUTED,
    FEATURE_GROUP,
    FORECAST_TARGET_YEAR,
    LAGGED_TARGET_COLUMN,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    STAGE2_EXTRA_FEATURES,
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
from matplotlib.lines import Line2D  # noqa: E402

TRAIN_YEAR, TEST_YEAR = 2024, 2025
SPECIFICATIONS = ["structural", "autoregressive"]
FEATURE_SETS = ["without_ai_oja", "with_ai_oja"]
FEATURE_SET_LABELS = {"without_ai_oja": "without AI and OJA features", "with_ai_oja": "with AI and OJA features"}
TIE_TOLERANCE = 0.05          # percentage points of RMSE, same rule as Stage 1
PERMUTATION_REPEATS = 30
LARGE_ERROR_THRESHOLD = 3.0
INTERVAL_COVERAGE = 0.80      # share of 2025 test errors covered by the forecast band


def in_sentence(label: str) -> str:
    """Lower-case the first letter of a label for use inside a sentence (acronyms stay)."""
    return label if label.split()[0].isupper() else label[0].lower() + label[1:]


def join_names(names: list[str]) -> str:
    """'A, B and C' from a list of names."""
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def feature_lists(specification: str, feature_set: str, model_key: str, with_country: bool = True) -> tuple[list[str], list[str]]:
    """Numeric and categorical predictors of one configuration."""
    numeric = list(STRUCTURAL_FEATURES)
    if specification == "autoregressive":
        numeric.append(LAGGED_TARGET_COLUMN)
    categorical = ["country"] if with_country else []
    if feature_set == "with_ai_oja":
        numeric += STAGE2_EXTRA_FEATURES
        if model_key not in LINEAR_MODELS:
            categorical.append(AI_GRANULARITY_COLUMN)   # the flag is a feature for the tree models
    return numeric, categorical


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #
def fit_configuration(rows: dict, specification: str, feature_set: str, model_key: str) -> dict:
    """Tune inside the training year, cross-validate on the pooled rows, test on 2025."""
    numeric, categorical = feature_lists(specification, feature_set, model_key)
    feature_columns = numeric + categorical
    parameters, grid_table = tune_with_group_kfold(
        model_key, STAGE2_PARAMETER_GRIDS[model_key], numeric, categorical, rows["train"], TARGET_COLUMN)
    pooled_cross_validation = group_kfold_metrics(model_key, parameters, numeric, categorical, rows["pooled"], TARGET_COLUMN)
    pipeline = build_pipeline(model_key, numeric, categorical, parameters)
    pipeline.fit(rows["train"][feature_columns], rows["train"][TARGET_COLUMN])
    test_prediction = pipeline.predict(rows["test"][feature_columns])
    return {
        "parameters": parameters, "grid_points": len(grid_table), "tuning_cv_rmse": float(grid_table["cv_rmse"].min()),
        "group_kfold": pooled_cross_validation, "test": regression_metrics(rows["test"][TARGET_COLUMN], test_prediction),
        "test_prediction": test_prediction, "pipeline": pipeline, "numeric": numeric, "categorical": categorical,
    }


def comparison_table(results: dict, baselines: dict, test_rows: pd.DataFrame) -> pd.DataFrame:
    """One row per specification x model: test and GroupKFold error without and with AI/OJA."""
    actual, regions = test_rows[TARGET_COLUMN].to_numpy(), test_rows["geo"].to_numpy()
    persistence_rmse = baselines["persistence"]["test"]["rmse"]
    table_rows = []
    for specification in SPECIFICATIONS:
        for model_key in MODEL_KEYS:
            without = results[(specification, "without_ai_oja", model_key)]
            with_features = results[(specification, "with_ai_oja", model_key)]
            interval_low, interval_high = bootstrap_rmse_difference(
                actual, with_features["test_prediction"], without["test_prediction"], regions)
            table_rows.append({
                "specification": specification, "model": MODEL_LABELS[model_key],
                "test_rmse_without": without["test"]["rmse"], "test_rmse_with": with_features["test"]["rmse"],
                "rmse_change_from_adding_ai_oja": with_features["test"]["rmse"] - without["test"]["rmse"],
                "change_ci95_low": interval_low, "change_ci95_high": interval_high,
                "reliable_improvement": "yes" if interval_high < 0 else "no",
                "test_mae_without": without["test"]["mae"], "test_mae_with": with_features["test"]["mae"],
                "test_r2_without": without["test"]["r2"], "test_r2_with": with_features["test"]["r2"],
                "group_kfold_rmse_without": without["group_kfold"]["rmse"],
                "group_kfold_rmse_with": with_features["group_kfold"]["rmse"],
                "group_kfold_change": with_features["group_kfold"]["rmse"] - without["group_kfold"]["rmse"],
                "best_test_rmse_vs_persistence_pct":
                    100 * (min(without["test"]["rmse"], with_features["test"]["rmse"]) / persistence_rmse - 1),
            })
    return pd.DataFrame(table_rows)


def select_preferred_configuration(results: dict, baselines: dict, test_rows: pd.DataFrame) -> tuple[tuple, list[tuple], dict]:
    """Lowest test RMSE; ties (within the tolerance) go to the more interpretable model,
    then to the smaller feature set, then to a reliable gain over persistence, then to the
    lower GroupKFold RMSE."""
    actual, regions = test_rows[TARGET_COLUMN].to_numpy(), test_rows["geo"].to_numpy()
    best_rmse = min(entry["test"]["rmse"] for entry in results.values())
    tied = [key for key, entry in results.items() if entry["test"]["rmse"] - best_rmse <= TIE_TOLERANCE]
    facts = {}
    for key in tied:
        _, interval_high = bootstrap_rmse_difference(
            actual, results[key]["test_prediction"], baselines["persistence"]["test_prediction"], regions)
        facts[key] = {"reliably_better_than_persistence": interval_high < 0, "ci95_high_vs_persistence": interval_high}
    preferred = min(tied, key=lambda key: (
        MODEL_KEYS.index(key[2]), key[1] == "with_ai_oja",
        not facts[key]["reliably_better_than_persistence"], results[key]["group_kfold"]["rmse"]))
    return preferred, tied, facts


def error_direction_row(label: str, actual: np.ndarray, predicted: np.ndarray, high_need_threshold: float) -> dict:
    """Both error directions; residual = actual - predicted, positive = under-prediction."""
    residual = actual - predicted
    under, over = residual[residual > 0], residual[residual < 0]
    is_high_need, flagged = actual >= high_need_threshold, predicted >= high_need_threshold
    return {
        "model": label, "n": len(residual), "mean_error_bias": residual.mean(),
        "under_predicted_n": len(under), "under_predicted_pct": 100 * len(under) / len(residual),
        "mean_under_prediction": under.mean() if len(under) else 0.0,
        "under_by_more_than_3_points": int((residual > LARGE_ERROR_THRESHOLD).sum()),
        "over_predicted_n": len(over), "over_predicted_pct": 100 * len(over) / len(residual),
        "mean_over_prediction": -over.mean() if len(over) else 0.0,
        "over_by_more_than_3_points": int((residual < -LARGE_ERROR_THRESHOLD).sum()),
        "high_need_region_years": int(is_high_need.sum()),
        "high_need_correctly_flagged": int((is_high_need & flagged).sum()),
        "high_need_missed": int((is_high_need & ~flagged).sum()),
        "false_alarms": int((~is_high_need & flagged).sum()),
    }


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def figure_with_vs_without(comparison: pd.DataFrame, baselines: dict) -> None:
    """fig_12: test RMSE of each model without and with the AI and OJA features."""
    persistence_rmse = baselines["persistence"]["test"]["rmse"]
    models = [MODEL_LABELS[key] for key in MODEL_KEYS]
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), sharex=True, sharey=True)
    for axis, specification in zip(axes, SPECIFICATIONS):
        part = comparison[comparison["specification"] == specification].set_index("model").reindex(models)
        positions = np.arange(len(models))
        axis.hlines(positions, part["test_rmse_without"], part["test_rmse_with"], color=COLOR_TEXT_MUTED, linewidth=1.4, zorder=2)
        axis.scatter(part["test_rmse_without"], positions, s=62, facecolor="white", edgecolor=COLOR_TEXT_MUTED, linewidth=1.6, zorder=3)
        axis.scatter(part["test_rmse_with"], positions, s=62, color=COLOR_BLUE, edgecolor="white", linewidth=0.8, zorder=4)
        for position, row in zip(positions, part.itertuples()):
            axis.text(max(row.test_rmse_without, row.test_rmse_with) + 0.07, position,
                      f"{row.rmse_change_from_adding_ai_oja:+.2f}", va="center", fontsize=8, color=COLOR_TEXT)
        axis.axvline(persistence_rmse, color=COLOR_TEXT, linewidth=1.1, zorder=1)
        axis.set_yticks(positions)
        axis.set_yticklabels(models)
        axis.set_title(f"{specification.capitalize()} specification")
        axis.set_xlabel(f"Test RMSE {TEST_YEAR}, percentage points")
        axis.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    axes[0].set_ylim(len(models) - 0.5, -0.9)
    axes[0].text(persistence_rmse + 0.04, -0.68, f"persistence {persistence_rmse:.2f}", fontsize=8.5, va="center", color=COLOR_TEXT)
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor="white", markeredgecolor=COLOR_TEXT_MUTED,
               markeredgewidth=1.6, label="without AI and OJA features"),
        Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=COLOR_BLUE, markeredgecolor="white",
               label="with AI and OJA features"),
    ]
    axes[1].legend(handles=handles, loc="lower right")
    figure.suptitle("Stage 2: does adding enterprise AI adoption and ICT job-ad share reduce the test error?\n"
                    "(numbers show the change in RMSE when the two features are added; negative = better)",
                    x=0.01, ha="left", fontsize=11, fontweight="bold")
    figure.tight_layout()
    save_figure(figure, "fig_12_stage2_with_vs_without_ai")

    improved = comparison[comparison["rmse_change_from_adding_ai_oja"] < 0]
    reliable = comparison[comparison["reliable_improvement"] == "yes"]
    largest_gain = comparison.loc[comparison["rmse_change_from_adding_ai_oja"].idxmin()]
    largest_loss = comparison.loc[comparison["rmse_change_from_adding_ai_oja"].idxmax()]
    cross_validation_improved = int((comparison["group_kfold_change"] < 0).sum())
    write_caption(
        "fig_12_stage2_with_vs_without_ai",
        f"Stage 2: test RMSE in {TEST_YEAR} without and with the AI and online-job-ad features",
        f"""Each model was trained on target year {TRAIN_YEAR} and tested on {TEST_YEAR}, once with the Stage 1
        features only (hollow marker) and once with enterprise AI adoption and the ICT-specialist share of online
        job ads added (filled marker), on exactly the same {int(baselines['n_test'])} test regions. Adding the two
        features lowers the test RMSE in {len(improved)} of the {len(comparison)} model and specification
        combinations and raises it in {len(comparison) - len(improved)}; the changes range from
        {largest_gain['rmse_change_from_adding_ai_oja']:+.2f} points ({in_sentence(largest_gain['model'])},
        {largest_gain['specification']}) to {largest_loss['rmse_change_from_adding_ai_oja']:+.2f}
        ({in_sentence(largest_loss['model'])}, {largest_loss['specification']}), with a mean of
        {comparison['rmse_change_from_adding_ai_oja'].mean():+.2f}. The 95% bootstrap interval of the change lies
        entirely below zero for {len(reliable)} of the {len(comparison)} combinations. Under GroupKFold by region on
        the pooled {TRAIN_YEAR}-{TEST_YEAR} rows the two features lower the RMSE in {cross_validation_improved} of
        {len(comparison)} combinations (mean change {comparison['group_kfold_change'].mean():+.2f} points). The
        vertical line is the persistence baseline ({baselines['persistence']['test']['rmse']:.2f} points).""",
    )


def figure_partial_dependence(pooled_rows: pd.DataFrame, pooled_models: dict, model_key: str) -> dict:
    """fig_13: partial dependence on AI adoption and the ICT-specialist job-ad share."""
    panels = [("ai_ent_share_lag1", "Enterprises using AI in t-1 (% of enterprises with 10+ employees)"),
              ("oja_ict_specialist_share_lag1", "ICT-specialist share of online job ads in t-1 (%)")]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    ranges = {}
    for axis, (feature, axis_label) in zip(axes, panels):
        for specification, color in (("structural", COLOR_BLUE), ("autoregressive", COLOR_ORANGE)):
            entry = pooled_models[specification]
            dependence = partial_dependence(entry["pipeline"], pooled_rows[entry["numeric"] + entry["categorical"]],
                                            features=[feature], kind="average", grid_resolution=40)
            average = dependence["average"][0]
            axis.plot(dependence["grid_values"][0], average, color=color, linewidth=2, label=f"{specification} specification")
            ranges[(feature, specification)] = (float(average.max() - average.min()), float(average[-1] - average[0]))
        # Deciles of the feature as a rug along the bottom edge (x in data units, y in axis units).
        deciles = np.quantile(pooled_rows[feature], np.arange(0.1, 1.0, 0.1))
        axis.plot(deciles, np.full(9, 0.03), "|", color=COLOR_TEXT_MUTED, markersize=9, transform=axis.get_xaxis_transform())
        axis.set_xlabel(axis_label)
    axes[0].set_ylabel("Average predicted youth unemployment rate (%)")
    axes[0].set_title("Enterprise AI adoption")
    axes[1].set_title("Digital labour demand")
    axes[1].legend(loc="best")
    figure.suptitle(f"{MODEL_LABELS[model_key]} with AI and OJA features, fitted on target years {TRAIN_YEAR}-{TEST_YEAR}",
                    x=0.01, ha="left", fontsize=10, color=COLOR_TEXT_MUTED)
    figure.tight_layout()
    save_figure(figure, "fig_13_stage2_partial_dependence_ai_oja")
    return ranges


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    panel = pd.read_csv(PROCESSED_DATA_DIR / "panel_stage2.csv")
    forecast_rows = pd.read_csv(PROCESSED_DATA_DIR / "panel_stage2_forecast_2026.csv")
    stage1_summary = json.loads((TABLES_DIR / "stage1_summary.json").read_text(encoding="utf-8"))

    print_section("SAMPLE AND SPLIT")
    sample = panel.dropna(subset=[LAGGED_TARGET_COLUMN]).reset_index(drop=True)
    rows = {
        "train": sample[sample["year"] == TRAIN_YEAR].reset_index(drop=True),
        "test": sample[sample["year"] == TEST_YEAR].reset_index(drop=True),
        "pooled": sample,
    }
    print(f"  panel: {len(panel)} region-years; {len(panel) - len(sample)} without a lagged target are left out "
          f"-> {len(sample)} rows, {sample['geo'].nunique()} regions")
    for name, subset in rows.items():
        print(f"  {name:7s} target year(s) {sorted(subset['year'].unique())}: {len(subset)} rows, mean target "
              f"{subset[TARGET_COLUMN].mean():.2f}%, sd {subset[TARGET_COLUMN].std():.2f}")
    granularity_share = sample[AI_GRANULARITY_COLUMN].value_counts(normalize=True) * 100
    print("  territorial level of the AI figure in the sample: "
          + ", ".join(f"{level} {share:.1f}%" for level, share in granularity_share.items()))

    print_section("BASELINES")
    baseline_predictions = {
        "persistence": persistence_prediction(rows["test"], LAGGED_TARGET_COLUMN),
        "country_mean": country_mean_prediction(rows["train"], rows["test"], TARGET_COLUMN),
    }
    baseline_cross_validation = baseline_group_kfold_metrics(rows["pooled"], TARGET_COLUMN, LAGGED_TARGET_COLUMN)
    baselines = {"n_test": len(rows["test"])}
    for key, prediction in baseline_predictions.items():
        baselines[key] = {"test": regression_metrics(rows["test"][TARGET_COLUMN], prediction),
                          "group_kfold": baseline_cross_validation[key], "test_prediction": prediction}
        print(f"  {MODEL_LABELS[key]:28s} test RMSE {baselines[key]['test']['rmse']:.3f}  MAE {baselines[key]['test']['mae']:.3f}  "
              f"R2 {baselines[key]['test']['r2']:.3f} | GroupKFold RMSE {baseline_cross_validation[key]['rmse']:.3f}")

    print_section("FIVE MODELS x TWO SPECIFICATIONS x TWO FEATURE SETS")
    results = {}
    for specification in SPECIFICATIONS:
        for feature_set in FEATURE_SETS:
            for model_key in MODEL_KEYS:
                entry = fit_configuration(rows, specification, feature_set, model_key)
                results[(specification, feature_set, model_key)] = entry
                print(f"  {specification:14s} {FEATURE_SET_LABELS[feature_set]:28s} {MODEL_LABELS[model_key]:24s} "
                      f"test RMSE {entry['test']['rmse']:.3f}  MAE {entry['test']['mae']:.3f}  R2 {entry['test']['r2']:.3f} | "
                      f"GroupKFold RMSE {entry['group_kfold']['rmse']:.3f} | {entry['parameters']}")

    print_section("TABLE: WITH VS WITHOUT AI AND OJA FEATURES")
    comparison = comparison_table(results, baselines, rows["test"])
    baseline_table = pd.DataFrame([
        {"specification": "baseline", "model": MODEL_LABELS[key], "test_rmse_without": baselines[key]["test"]["rmse"],
         "test_mae_without": baselines[key]["test"]["mae"], "test_r2_without": baselines[key]["test"]["r2"],
         "group_kfold_rmse_without": baselines[key]["group_kfold"]["rmse"]} for key in ("persistence", "country_mean")])
    with pd.option_context("display.width", 260):
        print(comparison.round(3).to_string(index=False))
    save_table(pd.concat([baseline_table, comparison], ignore_index=True), "tab_29_stage2_model_comparison")
    figure_with_vs_without(comparison, baselines)

    hyperparameters = pd.DataFrame([
        {"specification": specification, "feature_set": FEATURE_SET_LABELS[feature_set], "model": MODEL_LABELS[model_key],
         "grid_points": entry["grid_points"],
         "tuned_parameters": json.dumps(entry["parameters"]) if entry["parameters"] else "none (no hyperparameter)",
         "tuning_group_kfold_rmse_2024": entry["tuning_cv_rmse"]}
        for (specification, feature_set, model_key), entry in results.items()])
    save_table(hyperparameters, "tab_30_stage2_hyperparameters")

    # ---- Preferred Stage 2 model ---------------------------------------------------
    print_section("PREFERRED STAGE 2 MODEL")
    preferred_key, tied_keys, tied_facts = select_preferred_configuration(results, baselines, rows["test"])
    preferred_specification, preferred_feature_set, preferred_model = preferred_key
    preferred_entry = results[preferred_key]

    def describe(key: tuple) -> str:
        return f"{MODEL_LABELS[key[2]]}, {key[0]}, {FEATURE_SET_LABELS[key[1]]}"

    print(f"  lowest test RMSE: {min(entry['test']['rmse'] for entry in results.values()):.3f}; configurations within "
          f"{TIE_TOLERANCE} points:")
    for key in tied_keys:
        print(f"    - {describe(key)}: test RMSE {results[key]['test']['rmse']:.3f}, GroupKFold "
              f"{results[key]['group_kfold']['rmse']:.3f}, reliably better than persistence: "
              f"{'yes' if tied_facts[key]['reliably_better_than_persistence'] else 'no'}")
    persistence_rmse = baselines["persistence"]["test"]["rmse"]
    print(f"  preferred: {describe(preferred_key)} (test RMSE {preferred_entry['test']['rmse']:.3f}, "
          f"{100 * (preferred_entry['test']['rmse'] / persistence_rmse - 1):+.1f}% vs persistence {persistence_rmse:.3f})")
    if len(tied_keys) == 1:
        selection_sentence = (f"The preferred Stage 2 model is {in_sentence(describe(preferred_key))}: it has the lowest "
                              f"test RMSE ({preferred_entry['test']['rmse']:.2f} points) by more than {TIE_TOLERANCE} points.")
    else:
        selection_sentence = (
            f"{len(tied_keys)} configurations are within {TIE_TOLERANCE} points of the lowest test RMSE "
            f"({min(entry['test']['rmse'] for entry in results.values()):.2f}). Among them the preferred Stage 2 model is "
            f"{in_sentence(describe(preferred_key))} (test RMSE {preferred_entry['test']['rmse']:.2f}), chosen by the "
            f"tiebreakers in this order: more interpretable model, fewer features, reliable gain over persistence, "
            f"lower GroupKFold RMSE.")
    print(f"  {selection_sentence}")

    # ---- Where do AI and OJA rank? Permutation importance on the 2025 test set ------
    print_section("PERMUTATION IMPORTANCE ON THE 2025 TEST SET (models with AI and OJA features)")
    importance_parts = []
    for specification in SPECIFICATIONS:
        entry = results[(specification, "with_ai_oja", preferred_model)]
        feature_columns = entry["numeric"] + entry["categorical"]
        importance = permutation_importance(entry["pipeline"], rows["test"][feature_columns], rows["test"][TARGET_COLUMN],
                                            scoring="neg_root_mean_squared_error", n_repeats=PERMUTATION_REPEATS,
                                            random_state=RANDOM_SEED)
        table = pd.DataFrame({
            "specification": specification, "model": MODEL_LABELS[preferred_model], "feature": feature_columns,
            "label": [feature_label(feature) for feature in feature_columns],
            "group": [FEATURE_GROUP.get(feature, "autoregressive" if feature == LAGGED_TARGET_COLUMN else "context")
                      for feature in feature_columns],
            "rmse_increase": importance.importances_mean, "rmse_increase_sd": importance.importances_std,
        }).sort_values("rmse_increase", ascending=False).reset_index(drop=True)
        table["rank"] = table.index + 1
        importance_parts.append(table)
        stage2_features = table[table["feature"].isin(STAGE2_EXTRA_FEATURES + [AI_GRANULARITY_COLUMN])]
        print(f"  {specification} ({MODEL_LABELS[preferred_model]}): top 5 = "
              + "; ".join(f"{row.label} +{row.rmse_increase:.2f}" for row in table.head(5).itertuples()))
        print("    AI and OJA features: "
              + "; ".join(f"{row.label}: rank {row.rank} of {len(table)}, RMSE increase {row.rmse_increase:+.3f}"
                          for row in stage2_features.itertuples()))
    importance_table = pd.concat(importance_parts, ignore_index=True)
    save_table(importance_table, "tab_31_stage2_permutation_importance")

    # ---- Sensitivity: the same comparison without the country feature --------------
    # Most countries publish one national AI figure, so in a one-year sample that figure is
    # identical for all regions of the country and adds nothing once the country is known.
    # Without the country feature the AI figure can act as a country-level signal.
    print_section("SENSITIVITY: WITH VS WITHOUT AI AND OJA WHEN THE COUNTRY FEATURE IS LEFT OUT")
    sensitivity_rows = []
    for specification in SPECIFICATIONS:
        without_country = {}
        for feature_set in FEATURE_SETS:
            numeric, categorical = feature_lists(specification, feature_set, preferred_model, with_country=False)
            pipeline = build_pipeline(preferred_model, numeric, categorical,
                                      results[(specification, feature_set, preferred_model)]["parameters"])
            pipeline.fit(rows["train"][numeric + categorical], rows["train"][TARGET_COLUMN])
            without_country[feature_set] = pipeline.predict(rows["test"][numeric + categorical])
        actual = rows["test"][TARGET_COLUMN].to_numpy()
        rmse_without = regression_metrics(actual, without_country["without_ai_oja"])["rmse"]
        rmse_with = regression_metrics(actual, without_country["with_ai_oja"])["rmse"]
        interval_low, interval_high = bootstrap_rmse_difference(
            actual, without_country["with_ai_oja"], without_country["without_ai_oja"], rows["test"]["geo"].to_numpy())
        sensitivity_rows.append({
            "specification": specification, "model": MODEL_LABELS[preferred_model] + ", no country feature",
            "test_rmse_without": rmse_without, "test_rmse_with": rmse_with,
            "rmse_change_from_adding_ai_oja": rmse_with - rmse_without,
            "change_ci95_low": interval_low, "change_ci95_high": interval_high,
            "test_rmse_with_country_and_ai_oja": results[(specification, "with_ai_oja", preferred_model)]["test"]["rmse"],
        })
    sensitivity = pd.DataFrame(sensitivity_rows)
    print(sensitivity.round(3).to_string(index=False))
    save_table(sensitivity, "tab_32_stage2_sensitivity_without_country")

    # ---- Error direction of the preferred model -----------------------------------
    print_section("ERROR DIRECTION ON THE 2025 TEST SET")
    actual_test = rows["test"][TARGET_COLUMN].to_numpy()
    high_need_threshold = float(np.quantile(actual_test, 0.75))
    error_direction = pd.DataFrame([
        error_direction_row(describe(preferred_key), actual_test, preferred_entry["test_prediction"], high_need_threshold),
        error_direction_row(MODEL_LABELS["persistence"], actual_test, baselines["persistence"]["test_prediction"], high_need_threshold),
    ])
    error_direction.insert(1, "high_need_threshold_pct", high_need_threshold)
    print(error_direction.set_index("model").T.to_string(float_format=lambda value: f"{value:.2f}"))
    save_table(error_direction, "tab_33_stage2_error_direction")

    # ---- Partial dependence on the AI and OJA variables ----------------------------
    print_section("PARTIAL DEPENDENCE ON AI ADOPTION AND THE ICT JOB-AD SHARE")
    pooled_models = {}
    for specification in SPECIFICATIONS:
        entry = results[(specification, "with_ai_oja", preferred_model)]
        pipeline = build_pipeline(preferred_model, entry["numeric"], entry["categorical"], entry["parameters"])
        pipeline.fit(rows["pooled"][entry["numeric"] + entry["categorical"]], rows["pooled"][TARGET_COLUMN])
        pooled_models[specification] = {"pipeline": pipeline, "numeric": entry["numeric"], "categorical": entry["categorical"]}
    dependence_ranges = figure_partial_dependence(rows["pooled"], pooled_models, preferred_model)

    def describe_range(feature: str, specification: str) -> str:
        spread, end_minus_start = dependence_ranges[(feature, specification)]
        return f"{spread:.2f} points ({'lower' if end_minus_start < 0 else 'higher'} at the high end)"

    importance_lookup = importance_table.set_index(["specification", "feature"])
    write_caption(
        "fig_13_stage2_partial_dependence_ai_oja",
        "Partial dependence of the Stage 2 prediction on AI adoption and the ICT-specialist job-ad share",
        f"""Lines show the average prediction of the {in_sentence(MODEL_LABELS[preferred_model])} with AI and OJA
        features when one of the two variables is varied over its 5th to 95th percentile and everything else is
        held at its observed value (ticks mark the deciles). Across the range of enterprise AI adoption the average
        prediction varies by {describe_range('ai_ent_share_lag1', 'structural')} in the structural specification
        and by {describe_range('ai_ent_share_lag1', 'autoregressive')} in the autoregressive one; across the range
        of the ICT-specialist job-ad share it varies by
        {describe_range('oja_ict_specialist_share_lag1', 'structural')} and
        {describe_range('oja_ict_specialist_share_lag1', 'autoregressive')}. For comparison, the standard deviation
        of the target in this sample is {rows['pooled'][TARGET_COLUMN].std():.1f} points. On the {TEST_YEAR} test
        set, shuffling AI adoption changes the RMSE of the structural model by
        {importance_lookup.loc[('structural', 'ai_ent_share_lag1'), 'rmse_increase']:+.3f} points (rank
        {int(importance_lookup.loc[('structural', 'ai_ent_share_lag1'), 'rank'])} of
        {int((importance_table['specification'] == 'structural').sum())}) and shuffling the job-ad share by
        {importance_lookup.loc[('structural', 'oja_ict_specialist_share_lag1'), 'rmse_increase']:+.3f} (rank
        {int(importance_lookup.loc[('structural', 'oja_ict_specialist_share_lag1'), 'rank'])}). The AI figure is
        regional for only {granularity_share.get('NUTS2', 0):.0f}% of the region-years, so its curve mostly
        reflects differences between countries; neither curve is a causal effect.""",
    )

    # ---- Forward prediction for 2026 -------------------------------------------------
    print_section(f"FORWARD PREDICTION FOR {FORECAST_TARGET_YEAR}")
    # The preferred configuration is refitted on both years. If it needs the lagged target,
    # regions without a published 2025 value get the structural version of the same model.

    def fit_pooled(specification: str) -> dict:
        key = (specification, preferred_feature_set, preferred_model)
        numeric, categorical = results[key]["numeric"], results[key]["categorical"]
        pipeline = build_pipeline(preferred_model, numeric, categorical, results[key]["parameters"])
        pipeline.fit(rows["pooled"][numeric + categorical], rows["pooled"][TARGET_COLUMN])
        return {"pipeline": pipeline, "columns": numeric + categorical, "test_residuals":
                rows["test"][TARGET_COLUMN].to_numpy() - results[key]["test_prediction"]}

    forecast_models = {preferred_specification: fit_pooled(preferred_specification)}
    has_lagged_target = forecast_rows[LAGGED_TARGET_COLUMN].notna()
    needs_fallback = (preferred_specification == "autoregressive") & ~has_lagged_target
    if needs_fallback.any():
        forecast_models["structural"] = fit_pooled("structural")

    forecast = forecast_rows[["geo", "region_name", "country", "country_name"]].copy()
    forecast["observed_2025"] = forecast_rows[LAGGED_TARGET_COLUMN]
    forecast["predicted_2026"] = np.nan
    forecast["model_used"] = ""
    lower_quantile, upper_quantile = (1 - INTERVAL_COVERAGE) / 2, 1 - (1 - INTERVAL_COVERAGE) / 2
    forecast["interval_low"], forecast["interval_high"] = np.nan, np.nan
    for specification, selection in ((preferred_specification, ~needs_fallback), ("structural", needs_fallback)):
        if not selection.any() or specification not in forecast_models:
            continue
        model = forecast_models[specification]
        prediction = model["pipeline"].predict(forecast_rows.loc[selection, model["columns"]])
        forecast.loc[selection, "predicted_2026"] = prediction
        forecast.loc[selection, "model_used"] = (
            f"{MODEL_LABELS[preferred_model]}, {specification}, {FEATURE_SET_LABELS[preferred_feature_set]}"
            + (" (fallback: no published 2025 value)" if specification != preferred_specification else ""))
        # Empirical band: where the middle 80% of this model's 2025 test errors fell.
        forecast.loc[selection, "interval_low"] = prediction + np.quantile(model["test_residuals"], lower_quantile)
        forecast.loc[selection, "interval_high"] = prediction + np.quantile(model["test_residuals"], upper_quantile)
    forecast["interval_low"] = forecast["interval_low"].clip(lower=0)
    forecast["predicted_change_from_2025"] = forecast["predicted_2026"] - forecast["observed_2025"]

    # Cross-check: the preferred Stage 1 model, refitted on all target years 2016-2025
    # (it uses no AI or OJA feature), applied to the same 2025 features.
    stage1_panel = pd.read_csv(PROCESSED_DATA_DIR / "panel_stage1.csv").dropna(subset=[LAGGED_TARGET_COLUMN])
    stage1_parameters = stage1_summary["tuned_parameters"]
    stage1_model_key = stage1_summary["preferred_overall"]["model"]
    forecast["predicted_2026_stage1_model"] = np.nan
    for specification, selection in (("autoregressive", has_lagged_target), ("structural", ~has_lagged_target)):
        if not selection.any():
            continue
        numeric = STRUCTURAL_FEATURES + ["year", "covid_flag"] + ([LAGGED_TARGET_COLUMN] if specification == "autoregressive" else [])
        pipeline = build_pipeline(stage1_model_key, numeric, ["country"], stage1_parameters[specification][stage1_model_key])
        pipeline.fit(stage1_panel[numeric + ["country"]], stage1_panel[TARGET_COLUMN])
        forecast.loc[selection, "predicted_2026_stage1_model"] = pipeline.predict(forecast_rows.loc[selection, numeric + ["country"]])

    forecast[AI_GRANULARITY_COLUMN.replace("_lag1", "_2025")] = forecast_rows[AI_GRANULARITY_COLUMN]
    forecast["n_features_imputed_2025"] = forecast_rows["n_features_imputed"]
    forecast["rank_predicted_2026"] = forecast["predicted_2026"].rank(ascending=False, method="min").astype(int)
    forecast = forecast.sort_values("predicted_2026", ascending=False).reset_index(drop=True)
    save_table(forecast, "tab_34_forecast_2026_by_region", float_format="%.2f")

    both = forecast.dropna(subset=["predicted_2026", "predicted_2026_stage1_model"])
    agreement = float(both[["predicted_2026", "predicted_2026_stage1_model"]].corr().iloc[0, 1])
    mean_absolute_gap = float((both["predicted_2026"] - both["predicted_2026_stage1_model"]).abs().mean())
    with_observed = forecast.dropna(subset=["observed_2025"])
    print(f"  {len(forecast)} regions predicted; {int(needs_fallback.sum())} with the structural fallback "
          f"(no published 2025 value)")
    print(f"  predicted 2026: mean {forecast['predicted_2026'].mean():.2f}%, median {forecast['predicted_2026'].median():.2f}%, "
          f"range {forecast['predicted_2026'].min():.1f}% to {forecast['predicted_2026'].max():.1f}%")
    print(f"  regions with a 2025 value ({len(with_observed)}): mean predicted change "
          f"{with_observed['predicted_change_from_2025'].mean():+.2f} points; "
          f"{int((with_observed['predicted_change_from_2025'] > 1).sum())} regions predicted to rise by more than 1 point, "
          f"{int((with_observed['predicted_change_from_2025'] < -1).sum())} to fall by more than 1 point")
    print(f"  {int(INTERVAL_COVERAGE * 100)}% band from the {TEST_YEAR} test errors of the preferred model: "
          f"{np.quantile(forecast_models[preferred_specification]['test_residuals'], lower_quantile):+.2f} to "
          f"{np.quantile(forecast_models[preferred_specification]['test_residuals'], upper_quantile):+.2f} points around the prediction")
    print(f"  cross-check with the Stage 1 model ({MODEL_LABELS[stage1_model_key]}, fitted on 2016-2025): correlation "
          f"{agreement:.3f}, mean absolute difference {mean_absolute_gap:.2f} points")
    print("\n  Ten highest predicted rates for 2026:")
    print(forecast.head(10)[["rank_predicted_2026", "geo", "region_name", "country", "observed_2025", "predicted_2026",
                             "interval_low", "interval_high"]].round(1).to_string(index=False))

    # ---- Summary -----------------------------------------------------------------------
    summary = {
        "sample_rows": len(sample), "train_rows": len(rows["train"]), "test_rows": len(rows["test"]),
        "ai_granularity_share_pct": {level: float(share) for level, share in granularity_share.items()},
        "persistence_test_rmse": persistence_rmse, "country_mean_test_rmse": baselines["country_mean"]["test"]["rmse"],
        "persistence_group_kfold_rmse": baselines["persistence"]["group_kfold"]["rmse"],
        "preferred": {"specification": preferred_specification, "feature_set": preferred_feature_set,
                      "model": preferred_model, "description": describe(preferred_key),
                      "test": preferred_entry["test"], "group_kfold": preferred_entry["group_kfold"],
                      "parameters": preferred_entry["parameters"], "selection_sentence": selection_sentence,
                      "test_rmse_vs_persistence_pct": 100 * (preferred_entry["test"]["rmse"] / persistence_rmse - 1)},
        "ai_oja_effect": {
            "combinations": len(comparison),
            "improved_test_rmse": int((comparison["rmse_change_from_adding_ai_oja"] < 0).sum()),
            "reliable_improvements": int((comparison["reliable_improvement"] == "yes").sum()),
            "mean_change_test_rmse": float(comparison["rmse_change_from_adding_ai_oja"].mean()),
            "min_change_test_rmse": float(comparison["rmse_change_from_adding_ai_oja"].min()),
            "max_change_test_rmse": float(comparison["rmse_change_from_adding_ai_oja"].max()),
            "improved_group_kfold": int((comparison["group_kfold_change"] < 0).sum()),
            "mean_change_group_kfold_rmse": float(comparison["group_kfold_change"].mean()),
        },
        "forecast_2026": {
            "regions": len(forecast), "structural_fallback_regions": int(needs_fallback.sum()),
            "mean": float(forecast["predicted_2026"].mean()), "median": float(forecast["predicted_2026"].median()),
            "min": float(forecast["predicted_2026"].min()), "max": float(forecast["predicted_2026"].max()),
            "mean_predicted_change": float(with_observed["predicted_change_from_2025"].mean()),
            "interval_coverage": INTERVAL_COVERAGE,
            "stage1_cross_check_correlation": agreement, "stage1_cross_check_mean_abs_difference": mean_absolute_gap,
        },
        "error_direction": error_direction.set_index("model").to_dict(orient="index"),
    }
    (TABLES_DIR / "stage2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_section("SUMMARY OF STAGE 2")
    effect = summary["ai_oja_effect"]
    print(f"  Adding AI and OJA features: test RMSE lower in {effect['improved_test_rmse']} of {effect['combinations']} "
          f"combinations (reliably in {effect['reliable_improvements']}), mean change {effect['mean_change_test_rmse']:+.3f} "
          f"points (range {effect['min_change_test_rmse']:+.3f} to {effect['max_change_test_rmse']:+.3f}); GroupKFold RMSE "
          f"lower in {effect['improved_group_kfold']}, mean change {effect['mean_change_group_kfold_rmse']:+.3f}")
    print(f"  {selection_sentence}")
    print("  saved outputs/tables/stage2_summary.json")


if __name__ == "__main__":
    main()
