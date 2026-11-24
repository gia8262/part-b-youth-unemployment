"""Step 5: Stage 2 models. Does adding enterprise AI adoption and digital labour demand
improve the prediction? Plus the forward prediction for 2026.

Reads
    data/processed/panel_stage2.csv                 target years 2024-2025, features 2023-2024
    data/processed/panel_stage2_forecast_2026.csv   2025 features of all 244 regions
    data/processed/panel_stage1.csv                 for the cross-check forecast and the year of
                                                    each region's latest published rate
    data/processed/imputation_log.csv               which 2025 features are carried forward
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
    Preferred       two steps. (1) A model keeps the AI and OJA features only if they lower
                    its test RMSE reliably (bootstrap interval of the change below zero).
                    (2) Among the resulting candidates the rule of Stage 1 applies: lowest
                    test RMSE, interpretability as the tiebreaker. The script also reports how
                    close the best candidate of another model family is, how much a forest's
                    test RMSE moves with the random seed, and how much the forecast would
                    differ with that other candidate.
    Forecast        the preferred Stage 2 model is refitted on both years (2024-2025) and
                    applied to the 2025 features to predict 2026 for every region. The band
                    around a prediction is proportional to it, because errors grow with the
                    level of unemployment.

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

Run from the repository root:  python src/05_models_stage2.py   (several minutes, see README)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence, permutation_importance

from modelling import (
    HIGH_NEED_QUANTILE,
    LINEAR_MODELS,
    MODEL_KEYS,
    MODEL_LABELS,
    PERMUTATION_REPEATS,
    SEED_CHECK_REPETITIONS,
    STAGE1_SPECIFICATIONS,
    STAGE2_PARAMETER_GRIDS,
    TIE_TOLERANCE,
    baseline_group_kfold_metrics,
    bootstrap_rmse_difference,
    build_pipeline,
    country_mean_prediction,
    error_direction_row,
    group_kfold_metrics,
    persistence_prediction,
    rank_by_importance,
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
    FEATURE_LABELS,
    FORECAST_TARGET_YEAR,
    LAGGED_TARGET_COLUMN,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    STAGE2_EXTRA_FEATURES,
    STAGE2_TEST_YEAR,
    STAGE2_TRAIN_YEAR,
    STRUCTURAL_FEATURES,
    TABLES_DIR,
    TARGET_COLUMN,
    apply_plot_style,
    feature_label,
    in_sentence,
    print_section,
    save_figure,
    save_table,
    write_caption,
)

apply_plot_style()
import matplotlib.pyplot as plt  # noqa: E402  (imported after the backend is set)
from matplotlib.lines import Line2D  # noqa: E402

TRAIN_YEAR, TEST_YEAR = STAGE2_TRAIN_YEAR, STAGE2_TEST_YEAR
OBSERVED_YEAR = FORECAST_TARGET_YEAR - 1     # year of the features behind the forecast
SPECIFICATIONS = ["structural", "autoregressive"]
FEATURE_SETS = ["without_ai_oja", "with_ai_oja"]
FEATURE_SET_LABELS = {"without_ai_oja": "without AI and OJA features", "with_ai_oja": "with AI and OJA features"}
INTERVAL_COVERAGE = 0.80      # share of the test errors covered by the forecast band
# A change in RMSE smaller than this is rounding noise, not an effect: a tree that never
# splits on the added features gives the same predictions up to the 15th decimal.
UNCHANGED_TOLERANCE = 0.0005
LEVEL_GROUPS = ["lowest third", "middle third", "highest third"]   # of the predicted rates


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


def describe(configuration: tuple) -> str:
    """Readable name of a (specification, feature set, model) configuration."""
    specification, feature_set, model_key = configuration
    return f"{MODEL_LABELS[model_key]}, {specification}, {FEATURE_SET_LABELS[feature_set]}"


def direction_of(change: pd.Series) -> pd.Series:
    """'lower', 'unchanged' or 'higher' for a change in RMSE."""
    return pd.Series(np.select([change < -UNCHANGED_TOLERANCE, change > UNCHANGED_TOLERANCE], ["lower", "higher"],
                               default="unchanged"), index=change.index)


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #
def split_sample(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The modelling sample (rows with a lagged target) and its split into the two years."""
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
    return sample, rows


def evaluate_baselines(rows: dict) -> dict:
    """Test and GroupKFold metrics of the two baselines."""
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
    return baselines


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


def fit_all_configurations(rows: dict) -> dict:
    """Five models x two specifications x two feature sets."""
    results = {}
    for specification in SPECIFICATIONS:
        for feature_set in FEATURE_SETS:
            for model_key in MODEL_KEYS:
                entry = fit_configuration(rows, specification, feature_set, model_key)
                results[(specification, feature_set, model_key)] = entry
                print(f"  {specification:14s} {FEATURE_SET_LABELS[feature_set]:28s} {MODEL_LABELS[model_key]:24s} "
                      f"test RMSE {entry['test']['rmse']:.3f}  MAE {entry['test']['mae']:.3f}  R2 {entry['test']['r2']:.3f} | "
                      f"GroupKFold RMSE {entry['group_kfold']['rmse']:.3f} | {entry['parameters']}")
    return results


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
    table = pd.DataFrame(table_rows)
    table.insert(5, "test_rmse_direction", direction_of(table["rmse_change_from_adding_ai_oja"]))
    table["group_kfold_direction"] = direction_of(table["group_kfold_change"])
    return table


def summarise_effect(comparison: pd.DataFrame) -> dict:
    """In how many of the model and specification combinations do the AI and OJA features help?"""
    test_direction = comparison["test_rmse_direction"].value_counts()
    cross_validation_direction = comparison["group_kfold_direction"].value_counts()
    return {
        "combinations": len(comparison),
        "test_rmse_lower": int(test_direction.get("lower", 0)),
        "test_rmse_unchanged": int(test_direction.get("unchanged", 0)),
        "test_rmse_higher": int(test_direction.get("higher", 0)),
        "reliable_improvements": int((comparison["reliable_improvement"] == "yes").sum()),
        "mean_change_test_rmse": float(comparison["rmse_change_from_adding_ai_oja"].mean()),
        "min_change_test_rmse": float(comparison["rmse_change_from_adding_ai_oja"].min()),
        "max_change_test_rmse": float(comparison["rmse_change_from_adding_ai_oja"].max()),
        "group_kfold_lower": int(cross_validation_direction.get("lower", 0)),
        "group_kfold_unchanged": int(cross_validation_direction.get("unchanged", 0)),
        "group_kfold_higher": int(cross_validation_direction.get("higher", 0)),
        "mean_change_group_kfold_rmse": float(comparison["group_kfold_change"].mean()),
    }


def select_preferred_configuration(results: dict, comparison: pd.DataFrame, baselines: dict,
                                   test_rows: pd.DataFrame) -> dict:
    """Choose the preferred Stage 2 model in two steps.

    1. Feature set. A model keeps the AI and OJA features only if adding them lowers its
       test RMSE reliably (95% bootstrap interval of the change below zero). This is the
       question of the stage, and two extra features that have not earned their place
       should not be in the model that produces the forecast.
    2. Model. Among the resulting candidates (one per model and specification) the rule of
       Stage 1 applies: lowest test RMSE; candidates within TIE_TOLERANCE count as tied, and
       then the more interpretable model wins, then a reliable gain over persistence, then
       the lower GroupKFold RMSE.
    """
    actual, regions = test_rows[TARGET_COLUMN].to_numpy(), test_rows["geo"].to_numpy()
    reliable_gain_from_features = comparison.set_index(["specification", "model"])["reliable_improvement"] == "yes"
    candidates = [
        (specification, "with_ai_oja" if reliable_gain_from_features[(specification, MODEL_LABELS[model_key])]
         else "without_ai_oja", model_key)
        for specification in SPECIFICATIONS for model_key in MODEL_KEYS]
    best_rmse = min(results[key]["test"]["rmse"] for key in candidates)
    tied = [key for key in candidates if results[key]["test"]["rmse"] - best_rmse <= TIE_TOLERANCE]
    facts = {}
    for key in tied:
        _, interval_high = bootstrap_rmse_difference(
            actual, results[key]["test_prediction"], baselines["persistence"]["test_prediction"], regions)
        facts[key] = {"reliably_better_than_persistence": bool(interval_high < 0), "ci95_high_vs_persistence": interval_high}
    preferred = min(tied, key=lambda key: (
        MODEL_KEYS.index(key[2]), not facts[key]["reliably_better_than_persistence"], results[key]["group_kfold"]["rmse"]))
    # The closest candidate of another model family: how much depends on the choice of family?
    runner_up = min((key for key in candidates if key[2] != preferred[2]), key=lambda key: results[key]["test"]["rmse"])

    return {"key": preferred, "tied": tied, "facts": facts, "candidates": candidates, "runner_up": runner_up,
            "best_rmse": best_rmse}


def forest_seed_spread(rows: dict, results: dict, configuration: tuple) -> dict | None:
    """Test RMSE of a random-forest configuration refitted with other random seeds.

    Returns None for the other model families, which have no such randomness here.
    """
    if configuration[2] != "random_forest":
        return None
    entry = results[configuration]
    feature_columns = entry["numeric"] + entry["categorical"]
    rmses = []
    for seed in range(RANDOM_SEED + 1, RANDOM_SEED + 1 + SEED_CHECK_REPETITIONS):
        pipeline = build_pipeline(configuration[2], entry["numeric"], entry["categorical"], entry["parameters"])
        pipeline.named_steps["model"].set_params(random_state=seed)
        pipeline.fit(rows["train"][feature_columns], rows["train"][TARGET_COLUMN])
        rmses.append(regression_metrics(rows["test"][TARGET_COLUMN], pipeline.predict(rows["test"][feature_columns]))["rmse"])
    return {"seeds": len(rmses), "min_rmse": float(min(rmses)), "max_rmse": float(max(rmses)),
            "sd_rmse": float(np.std(rmses, ddof=1))}


def selection_sentence(results: dict, selection: dict, seed_spread: dict | None) -> str:
    """Why this configuration is preferred, written from the numbers of the selection."""
    preferred, runner_up, tied, candidates = selection["key"], selection["runner_up"], selection["tied"], selection["candidates"]
    preferred_rmse, runner_up_rmse = results[preferred]["test"]["rmse"], results[runner_up]["test"]["rmse"]
    gap = runner_up_rmse - preferred_rmse
    candidates_with_features = sum(key[1] == "with_ai_oja" for key in candidates)
    sentence = (f"A model keeps the AI and OJA features only if they lower its test RMSE reliably, which is the case for "
                f"{candidates_with_features} of the {len(candidates)} model and specification combinations. Among the "
                f"resulting {len(candidates)} candidates the preferred Stage 2 model is {in_sentence(describe(preferred))} "
                f"(test RMSE {preferred_rmse:.3f} points)")
    if len(tied) == 1:
        sentence += f": it has the lowest test RMSE by more than the tolerance of {TIE_TOLERANCE} points."
    else:
        sentence += (f": {len(tied)} candidates are within {TIE_TOLERANCE} points of the lowest test RMSE "
                     f"({selection['best_rmse']:.3f}) and it is chosen among them by the tiebreakers, in this order: more "
                     f"interpretable model, reliable gain over persistence, lower GroupKFold RMSE.")
    sentence += (f" The best candidate of another model family is {in_sentence(describe(runner_up))} with "
                 f"{runner_up_rmse:.3f}, {abs(gap):.3f} points {'behind' if gap > 0 else 'ahead'}.")
    if seed_spread is not None:
        sentence += (f" Refitted with {seed_spread['seeds']} other random seeds, the preferred forest has a test RMSE between "
                     f"{seed_spread['min_rmse']:.3f} and {seed_spread['max_rmse']:.3f}.")
        # Would the other family count as tied (and win, if it is more interpretable) for some seed?
        if len(tied) == 1 and runner_up_rmse - seed_spread["max_rmse"] <= TIE_TOLERANCE:
            sentence += (" For some seeds the gap is inside the tolerance, so the two families are equivalent for "
                         "practical purposes on this test set; the forecast under each is compared below.")
        elif len(tied) == 1:
            sentence += (" With each of them it stays ahead of the other family by more than the tolerance, but only "
                         "just: the two families are close on this test set, and the forecast under each is compared below.")
    return sentence


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def figure_with_vs_without(comparison: pd.DataFrame, baselines: dict, effect: dict) -> None:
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
            # Three decimals: several changes are smaller than 0.005 and would read as "-0.00".
            change_text = "no change" if row.test_rmse_direction == "unchanged" else f"{row.rmse_change_from_adding_ai_oja:+.3f}"
            # White backing so the persistence line never runs through a number.
            axis.text(max(row.test_rmse_without, row.test_rmse_with) + 0.07, position, change_text, va="center",
                      fontsize=8, color=COLOR_TEXT, zorder=5, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})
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

    largest_gain = comparison.loc[comparison["rmse_change_from_adding_ai_oja"].idxmin()]
    largest_loss = comparison.loc[comparison["rmse_change_from_adding_ai_oja"].idxmax()]
    write_caption(
        "fig_12_stage2_with_vs_without_ai",
        f"Stage 2: test RMSE in {TEST_YEAR} without and with the AI and online-job-ad features",
        f"""Each model was trained on target year {TRAIN_YEAR} and tested on {TEST_YEAR}, once with the Stage 1
        features only (hollow marker) and once with enterprise AI adoption and the ICT-specialist share of online
        job ads added (filled marker), on exactly the same {int(baselines['n_test'])} test regions. Of the
        {effect['combinations']} model and specification combinations, adding the two features lowers the test RMSE
        in {effect['test_rmse_lower']}, leaves it unchanged in {effect['test_rmse_unchanged']} (a tree that never
        splits on them) and raises it in {effect['test_rmse_higher']}; the changes range from
        {largest_gain['rmse_change_from_adding_ai_oja']:+.2f} points ({in_sentence(largest_gain['model'])},
        {largest_gain['specification']}) to {largest_loss['rmse_change_from_adding_ai_oja']:+.2f}
        ({in_sentence(largest_loss['model'])}, {largest_loss['specification']}), with a mean of
        {effect['mean_change_test_rmse']:+.2f}. The 95% bootstrap interval of the change lies
        entirely below zero for {effect['reliable_improvements']} of the {effect['combinations']} combinations. Under
        GroupKFold by region on the pooled {TRAIN_YEAR}-{TEST_YEAR} rows the two features lower the RMSE in
        {effect['group_kfold_lower']} combinations, leave it unchanged in {effect['group_kfold_unchanged']} and
        raise it in {effect['group_kfold_higher']} (mean change {effect['mean_change_group_kfold_rmse']:+.2f} points).
        The vertical line is the persistence baseline ({baselines['persistence']['test']['rmse']:.2f} points).""",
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
# Interpretation of the AI and OJA features
# --------------------------------------------------------------------------- #
def permutation_importance_table(rows: dict, results: dict, model_key: str) -> pd.DataFrame:
    """Permutation importance on the 2025 test set of the models WITH the AI and OJA features."""
    importance_parts = []
    for specification in SPECIFICATIONS:
        entry = results[(specification, "with_ai_oja", model_key)]
        feature_columns = entry["numeric"] + entry["categorical"]
        importance = permutation_importance(entry["pipeline"], rows["test"][feature_columns], rows["test"][TARGET_COLUMN],
                                            scoring="neg_root_mean_squared_error", n_repeats=PERMUTATION_REPEATS,
                                            random_state=RANDOM_SEED)
        table = pd.DataFrame({
            "specification": specification, "model": MODEL_LABELS[model_key], "feature": feature_columns,
            "label": [feature_label(feature) for feature in feature_columns],
            "group": [FEATURE_GROUP.get(feature, "autoregressive" if feature == LAGGED_TARGET_COLUMN else "context")
                      for feature in feature_columns],
            "rmse_increase": importance.importances_mean, "rmse_increase_sd": importance.importances_std,
        })
        table = rank_by_importance(table)
        importance_parts.append(table)
        stage2_features = table[table["feature"].isin(STAGE2_EXTRA_FEATURES + [AI_GRANULARITY_COLUMN])]
        print(f"  {specification} ({MODEL_LABELS[model_key]}): top 5 = "
              + "; ".join(f"{row.label} +{row.rmse_increase:.2f}" for row in table.head(5).itertuples()))
        print("    AI and OJA features: "
              + "; ".join(f"{row.label}: rank {row.rank} of {len(table)}, RMSE increase {row.rmse_increase:+.3f}"
                          for row in stage2_features.itertuples()))
    importance_table = pd.concat(importance_parts, ignore_index=True)
    save_table(importance_table, "tab_31_stage2_permutation_importance")
    return importance_table


def sensitivity_without_country(rows: dict, results: dict, model_key: str) -> pd.DataFrame:
    """The with-versus-without comparison again, with the country feature left out.

    Most countries publish one national AI figure, so in a one-year sample that figure is
    identical for all regions of the country and adds nothing once the country is known.
    Without the country feature the AI figure can act as a country-level signal.
    """
    actual, regions = rows["test"][TARGET_COLUMN].to_numpy(), rows["test"]["geo"].to_numpy()
    sensitivity_rows = []
    for specification in SPECIFICATIONS:
        prediction = {}
        for feature_set in FEATURE_SETS:
            numeric, categorical = feature_lists(specification, feature_set, model_key, with_country=False)
            pipeline = build_pipeline(model_key, numeric, categorical, results[(specification, feature_set, model_key)]["parameters"])
            pipeline.fit(rows["train"][numeric + categorical], rows["train"][TARGET_COLUMN])
            prediction[feature_set] = pipeline.predict(rows["test"][numeric + categorical])
        rmse_without = regression_metrics(actual, prediction["without_ai_oja"])["rmse"]
        rmse_with = regression_metrics(actual, prediction["with_ai_oja"])["rmse"]
        interval_low, interval_high = bootstrap_rmse_difference(
            actual, prediction["with_ai_oja"], prediction["without_ai_oja"], regions)
        sensitivity_rows.append({
            "specification": specification, "model": MODEL_LABELS[model_key] + ", no country feature",
            "test_rmse_without": rmse_without, "test_rmse_with": rmse_with,
            "rmse_change_from_adding_ai_oja": rmse_with - rmse_without,
            "change_ci95_low": interval_low, "change_ci95_high": interval_high,
            "test_rmse_with_country_and_ai_oja": results[(specification, "with_ai_oja", model_key)]["test"]["rmse"],
        })
    sensitivity = pd.DataFrame(sensitivity_rows)
    print(sensitivity.round(3).to_string(index=False))
    save_table(sensitivity, "tab_32_stage2_sensitivity_without_country")
    return sensitivity


def partial_dependence_figure_and_caption(rows: dict, results: dict, model_key: str, importance_table: pd.DataFrame,
                                          ai_regional_share_pct: float) -> None:
    """fig_13 and its caption, for the models with AI and OJA refitted on both years."""
    pooled_models = {}
    for specification in SPECIFICATIONS:
        entry = results[(specification, "with_ai_oja", model_key)]
        pipeline = build_pipeline(model_key, entry["numeric"], entry["categorical"], entry["parameters"])
        pipeline.fit(rows["pooled"][entry["numeric"] + entry["categorical"]], rows["pooled"][TARGET_COLUMN])
        pooled_models[specification] = {"pipeline": pipeline, "numeric": entry["numeric"], "categorical": entry["categorical"]}
    dependence_ranges = figure_partial_dependence(rows["pooled"], pooled_models, model_key)

    def describe_range(feature: str, specification: str) -> str:
        spread, end_minus_start = dependence_ranges[(feature, specification)]
        return f"{spread:.2f} points ({'lower' if end_minus_start < 0 else 'higher'} at the high end)"

    importance_lookup = importance_table.set_index(["specification", "feature"])
    write_caption(
        "fig_13_stage2_partial_dependence_ai_oja",
        "Partial dependence of the Stage 2 prediction on AI adoption and the ICT-specialist job-ad share",
        f"""Lines show the average prediction of the {in_sentence(MODEL_LABELS[model_key])} with AI and OJA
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
        regional for only {ai_regional_share_pct:.0f}% of the {len(rows['pooled'])} region-years in this sample, so
        its curve mostly reflects differences between countries; neither curve is a causal effect.""",
    )


# --------------------------------------------------------------------------- #
# Forward prediction
# --------------------------------------------------------------------------- #
def relative_error_band(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    """Factors that enclose the middle INTERVAL_COVERAGE share of actual / predicted on a test set.

    The band of a forecast is then [prediction x low factor, prediction x high factor]:
    it widens with the predicted rate, as the test errors do.
    """
    ratio = np.asarray(actual, dtype=float) / np.asarray(predicted, dtype=float)
    return float(np.quantile(ratio, (1 - INTERVAL_COVERAGE) / 2)), float(np.quantile(ratio, 1 - (1 - INTERVAL_COVERAGE) / 2))


def band_coverage_by_level(actual: np.ndarray, predicted: np.ndarray) -> pd.DataFrame:
    """Share of test values inside the band, by third of the predicted rate, for the
    proportional band and for a band of constant width (same nominal coverage)."""
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    low_factor, high_factor = relative_error_band(actual, predicted)
    residual = actual - predicted
    low_shift, high_shift = np.quantile(residual, [(1 - INTERVAL_COVERAGE) / 2, 1 - (1 - INTERVAL_COVERAGE) / 2])
    inside = pd.DataFrame({
        "level_group": pd.qcut(predicted, 3, labels=LEVEL_GROUPS),
        "proportional_band": (actual >= predicted * low_factor) & (actual <= predicted * high_factor),
        "constant_width_band": (actual >= predicted + low_shift) & (actual <= predicted + high_shift),
    })
    coverage = inside.groupby("level_group", observed=True)[["proportional_band", "constant_width_band"]].mean() * 100
    coverage.insert(0, "test_region_years", inside.groupby("level_group", observed=True).size())
    return coverage.reset_index()


def features_carried_forward(n_regions: int) -> list[str]:
    """Labels of the features whose value for the latest year is carried forward in every region,
    i.e. that are not published yet for that year."""
    imputation_log = pd.read_csv(PROCESSED_DATA_DIR / "imputation_log.csv")
    latest = imputation_log[(imputation_log["indicator_year"] == OBSERVED_YEAR) & (imputation_log["method"] == "carried_forward")]
    carried_everywhere = latest.groupby("indicator")["geo"].nunique()
    labels = []
    for indicator in carried_everywhere.index[carried_everywhere == n_regions]:
        column = next(name for name in (f"{indicator}_lag1", f"log_{indicator}_lag1") if name in FEATURE_LABELS)
        labels.append(FEATURE_LABELS[column])
    return labels


def forecast_next_year(rows: dict, results: dict, preferred_key: tuple, runner_up_key: tuple,
                       forecast_rows: pd.DataFrame, stage1_summary: dict) -> tuple[pd.DataFrame, dict]:
    """Predict the forecast year for every region with the preferred Stage 2 model.

    The preferred configuration is refitted on both years. If it needs the lagged target,
    regions without a published rate for the latest year get the structural version of the
    same model. Two cross-checks are added: the forecast of the best candidate of another
    model family, and that of the preferred Stage 1 model. Returns the forecast table and
    the numbers quoted about it.
    """
    has_lagged_target = forecast_rows[LAGGED_TARGET_COLUMN].notna()

    def predict_all_regions(configuration: tuple) -> pd.DataFrame:
        """Prediction, band and model label for every region under one configuration.

        The configuration is refitted on both years. If it is autoregressive, regions without
        a lagged target are predicted with its structural version.
        """
        own_specification, feature_set, model_key = configuration
        needs_fallback = (own_specification == "autoregressive") & ~has_lagged_target
        output = pd.DataFrame({"prediction": np.nan, "band_low": np.nan, "band_high": np.nan, "model_used": ""},
                              index=forecast_rows.index)
        for specification, selection in ((own_specification, ~needs_fallback), ("structural", needs_fallback)):
            if not selection.any():
                continue
            key = (specification, feature_set, model_key)
            columns = results[key]["numeric"] + results[key]["categorical"]
            pipeline = build_pipeline(model_key, results[key]["numeric"], results[key]["categorical"], results[key]["parameters"])
            pipeline.fit(rows["pooled"][columns], rows["pooled"][TARGET_COLUMN])
            prediction = pipeline.predict(forecast_rows.loc[selection, columns])
            # The band comes from the test errors of the same configuration trained on the first year only.
            low_factor, high_factor = relative_error_band(rows["test"][TARGET_COLUMN], results[key]["test_prediction"])
            output.loc[selection, "prediction"] = prediction
            output.loc[selection, "band_low"], output.loc[selection, "band_high"] = prediction * low_factor, prediction * high_factor
            output.loc[selection, "model_used"] = describe(key) + (
                f" (fallback: no published {OBSERVED_YEAR} value)" if specification != own_specification else "")
        return output

    preferred_forecast = predict_all_regions(preferred_key)
    needs_fallback = preferred_forecast["model_used"].str.contains("fallback")
    forecast = forecast_rows[["geo", "region_name", "country", "country_name"]].copy()
    forecast["observed_2025"] = forecast_rows[LAGGED_TARGET_COLUMN]
    forecast["predicted_2026"] = preferred_forecast["prediction"]
    forecast["model_used"] = preferred_forecast["model_used"]
    forecast["interval_low"], forecast["interval_high"] = preferred_forecast["band_low"], preferred_forecast["band_high"]
    forecast["predicted_change_from_2025"] = forecast["predicted_2026"] - forecast["observed_2025"]
    # The same forecast under the best candidate of another model family.
    forecast["predicted_2026_runner_up"] = predict_all_regions(runner_up_key)["prediction"]

    # Year of each region's latest published rate: a fallback region may not have had one for years.
    stage1_panel = pd.read_csv(PROCESSED_DATA_DIR / "panel_stage1.csv")
    forecast["latest_published_rate_year"] = forecast["geo"].map(stage1_panel.groupby("geo")["year"].max()).astype("Int64")

    # Cross-check: the preferred Stage 1 model, refitted on all target years with a lagged
    # target (it uses no AI or OJA feature), applied to the same features.
    stage1_rows = stage1_panel.dropna(subset=[LAGGED_TARGET_COLUMN])
    stage1_model_key = stage1_summary["preferred_overall"]["model"]
    stage1_specification = stage1_summary["preferred_overall"]["specification"]
    usable = has_lagged_target if stage1_specification == "autoregressive" else pd.Series(True, index=forecast_rows.index)
    forecast["predicted_2026_stage1_model"] = np.nan
    for specification, selection in ((stage1_specification, usable), ("structural", ~usable)):
        if not selection.any():
            continue
        columns = STAGE1_SPECIFICATIONS[specification] + ["country"]
        pipeline = build_pipeline(stage1_model_key, STAGE1_SPECIFICATIONS[specification], ["country"],
                                  stage1_summary["tuned_parameters"][specification][stage1_model_key])
        pipeline.fit(stage1_rows[columns], stage1_rows[TARGET_COLUMN])
        forecast.loc[selection, "predicted_2026_stage1_model"] = pipeline.predict(forecast_rows.loc[selection, columns])

    forecast[AI_GRANULARITY_COLUMN.replace("_lag1", "_2025")] = forecast_rows[AI_GRANULARITY_COLUMN]
    forecast["n_features_imputed_2025"] = forecast_rows["n_features_imputed"]
    forecast["rank_predicted_2026"] = forecast["predicted_2026"].rank(ascending=False, method="min").astype(int)
    forecast = forecast.sort_values("predicted_2026", ascending=False).reset_index(drop=True)
    save_table(forecast, "tab_34_forecast_2026_by_region", float_format="%.2f")

    both = forecast.dropna(subset=["predicted_2026", "predicted_2026_stage1_model"])
    with_observed = forecast.dropna(subset=["observed_2025"])
    fallback = forecast[forecast["model_used"].str.contains("fallback")]
    preferred_band = relative_error_band(rows["test"][TARGET_COLUMN], results[preferred_key]["test_prediction"])
    runner_up_gap = (forecast["predicted_2026"] - forecast["predicted_2026_runner_up"]).abs()
    coverage = band_coverage_by_level(rows["test"][TARGET_COLUMN], results[preferred_key]["test_prediction"])
    facts = {
        "regions": len(forecast), "structural_fallback_regions": int(needs_fallback.sum()),
        "fallback_regions_never_published": int(fallback["latest_published_rate_year"].isna().sum()),
        "fallback_regions_latest_rate_before_2023": int((fallback["latest_published_rate_year"] < TRAIN_YEAR - 1).sum()),
        "mean": float(forecast["predicted_2026"].mean()), "median": float(forecast["predicted_2026"].median()),
        "min": float(forecast["predicted_2026"].min()), "max": float(forecast["predicted_2026"].max()),
        "mean_predicted_change": float(with_observed["predicted_change_from_2025"].mean()),
        "interval_coverage": INTERVAL_COVERAGE,
        "band_low_factor": preferred_band[0], "band_high_factor": preferred_band[1],
        "band_coverage_by_level": coverage.set_index("level_group").to_dict(orient="index"),
        "features_carried_forward": features_carried_forward(len(forecast)),
        "runner_up_cross_check_correlation": float(forecast[["predicted_2026", "predicted_2026_runner_up"]].corr().iloc[0, 1]),
        "runner_up_cross_check_mean_abs_difference": float(runner_up_gap.mean()),
        "runner_up_cross_check_max_abs_difference": float(runner_up_gap.max()),
        "stage1_cross_check_correlation": float(both[["predicted_2026", "predicted_2026_stage1_model"]].corr().iloc[0, 1]),
        "stage1_cross_check_mean_abs_difference":
            float((both["predicted_2026"] - both["predicted_2026_stage1_model"]).abs().mean()),
    }

    print(f"  {len(forecast)} regions predicted; {facts['structural_fallback_regions']} with the structural fallback "
          f"(no published {OBSERVED_YEAR} value; {facts['fallback_regions_never_published']} of them never had a published "
          f"rate, {facts['fallback_regions_latest_rate_before_2023']} last had one before {TRAIN_YEAR - 1})")
    print(f"  predicted {FORECAST_TARGET_YEAR}: mean {facts['mean']:.2f}%, median {facts['median']:.2f}%, "
          f"range {facts['min']:.1f}% to {facts['max']:.1f}%")
    print(f"  regions with a {OBSERVED_YEAR} value ({len(with_observed)}): mean predicted change "
          f"{facts['mean_predicted_change']:+.2f} points; "
          f"{int((with_observed['predicted_change_from_2025'] > 1).sum())} regions predicted to rise by more than 1 point, "
          f"{int((with_observed['predicted_change_from_2025'] < -1).sum())} to fall by more than 1 point")
    print(f"  {int(INTERVAL_COVERAGE * 100)}% band from the {TEST_YEAR} test errors of the preferred model: "
          f"{100 * (preferred_band[0] - 1):+.0f}% to {100 * (preferred_band[1] - 1):+.0f}% of the predicted rate")
    print("  share of test values inside the band, by third of the predicted rate:")
    print(coverage.round(1).to_string(index=False))
    print(f"  {OBSERVED_YEAR} features carried forward in every region: {facts['features_carried_forward']}")
    print(f"  cross-check with the runner-up ({describe(runner_up_key)}): correlation "
          f"{facts['runner_up_cross_check_correlation']:.3f}, mean absolute difference "
          f"{facts['runner_up_cross_check_mean_abs_difference']:.2f} points, largest "
          f"{facts['runner_up_cross_check_max_abs_difference']:.1f}")
    print(f"  cross-check with the Stage 1 model ({MODEL_LABELS[stage1_model_key]}, {stage1_specification}): correlation "
          f"{facts['stage1_cross_check_correlation']:.3f}, mean absolute difference "
          f"{facts['stage1_cross_check_mean_abs_difference']:.2f} points")
    print(f"\n  Ten highest predicted rates for {FORECAST_TARGET_YEAR}:")
    print(forecast.head(10)[["rank_predicted_2026", "geo", "region_name", "country", "observed_2025", "predicted_2026",
                             "interval_low", "interval_high"]].round(1).to_string(index=False))
    return forecast, facts


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    panel = pd.read_csv(PROCESSED_DATA_DIR / "panel_stage2.csv")
    forecast_rows = pd.read_csv(PROCESSED_DATA_DIR / "panel_stage2_forecast_2026.csv")
    stage1_summary = json.loads((TABLES_DIR / "stage1_summary.json").read_text(encoding="utf-8"))

    print_section("SAMPLE AND SPLIT")
    sample, rows = split_sample(panel)
    granularity_share = sample[AI_GRANULARITY_COLUMN].value_counts(normalize=True) * 100
    print("  territorial level of the AI figure in the sample: "
          + ", ".join(f"{level} {share:.1f}%" for level, share in granularity_share.items()))

    print_section("BASELINES")
    baselines = evaluate_baselines(rows)
    persistence_rmse = baselines["persistence"]["test"]["rmse"]

    print_section("FIVE MODELS x TWO SPECIFICATIONS x TWO FEATURE SETS")
    results = fit_all_configurations(rows)

    print_section("TABLE: WITH VS WITHOUT AI AND OJA FEATURES")
    comparison = comparison_table(results, baselines, rows["test"])
    effect = summarise_effect(comparison)
    baseline_table = pd.DataFrame([
        {"specification": "baseline", "model": MODEL_LABELS[key], "test_rmse_without": baselines[key]["test"]["rmse"],
         "test_mae_without": baselines[key]["test"]["mae"], "test_r2_without": baselines[key]["test"]["r2"],
         "group_kfold_rmse_without": baselines[key]["group_kfold"]["rmse"]} for key in ("persistence", "country_mean")])
    with pd.option_context("display.width", 260):
        print(comparison.round(3).to_string(index=False))
    save_table(pd.concat([baseline_table, comparison], ignore_index=True), "tab_29_stage2_model_comparison")
    figure_with_vs_without(comparison, baselines, effect)

    hyperparameters = pd.DataFrame([
        {"specification": specification, "feature_set": FEATURE_SET_LABELS[feature_set], "model": MODEL_LABELS[model_key],
         "grid_points": entry["grid_points"],
         "tuned_parameters": json.dumps(entry["parameters"]) if entry["parameters"] else "none (no hyperparameter)",
         f"tuning_group_kfold_rmse_{TRAIN_YEAR}": entry["tuning_cv_rmse"]}
        for (specification, feature_set, model_key), entry in results.items()])
    save_table(hyperparameters, "tab_30_stage2_hyperparameters")

    print_section("PREFERRED STAGE 2 MODEL")
    selection = select_preferred_configuration(results, comparison, baselines, rows["test"])
    preferred_key = selection["key"]
    preferred_specification, preferred_feature_set, preferred_model = preferred_key
    preferred_entry = results[preferred_key]
    print(f"  candidates within {TIE_TOLERANCE} points of the lowest test RMSE:")
    for key in selection["tied"]:
        print(f"    - {describe(key)}: test RMSE {results[key]['test']['rmse']:.3f}, GroupKFold "
              f"{results[key]['group_kfold']['rmse']:.3f}, reliably better than persistence: "
              f"{'yes' if selection['facts'][key]['reliably_better_than_persistence'] else 'no'}")
    print(f"  preferred: {describe(preferred_key)} (test RMSE {preferred_entry['test']['rmse']:.3f}, "
          f"{100 * (preferred_entry['test']['rmse'] / persistence_rmse - 1):+.1f}% vs persistence {persistence_rmse:.3f})")
    seed_spread = forest_seed_spread(rows, results, preferred_key)
    selection["selection_sentence"] = selection_sentence(results, selection, seed_spread)
    print(f"  {selection['selection_sentence']}")

    print_section(f"PERMUTATION IMPORTANCE ON THE {TEST_YEAR} TEST SET (models with AI and OJA features)")
    importance_table = permutation_importance_table(rows, results, preferred_model)

    print_section("SENSITIVITY: WITH VS WITHOUT AI AND OJA WHEN THE COUNTRY FEATURE IS LEFT OUT")
    sensitivity_without_country(rows, results, preferred_model)

    print_section(f"ERROR DIRECTION ON THE {TEST_YEAR} TEST SET")
    actual_test = rows["test"][TARGET_COLUMN].to_numpy()
    high_need_threshold = float(np.quantile(actual_test, HIGH_NEED_QUANTILE))
    error_direction = pd.DataFrame([
        error_direction_row(describe(preferred_key), actual_test, preferred_entry["test_prediction"], high_need_threshold),
        error_direction_row(MODEL_LABELS["persistence"], actual_test, baselines["persistence"]["test_prediction"], high_need_threshold),
    ])
    error_direction.insert(1, "high_need_threshold_pct", high_need_threshold)
    print(error_direction.set_index("model").T.to_string(float_format=lambda value: f"{value:.2f}"))
    save_table(error_direction, "tab_33_stage2_error_direction")

    print_section("PARTIAL DEPENDENCE ON AI ADOPTION AND THE ICT JOB-AD SHARE")
    partial_dependence_figure_and_caption(rows, results, preferred_model, importance_table, granularity_share.get("NUTS2", 0))

    print_section(f"FORWARD PREDICTION FOR {FORECAST_TARGET_YEAR}")
    _, forecast_facts = forecast_next_year(rows, results, preferred_key, selection["runner_up"], forecast_rows, stage1_summary)

    summary = {
        "sample_rows": len(sample), "train_rows": len(rows["train"]), "test_rows": len(rows["test"]),
        "ai_granularity_share_pct": {level: float(share) for level, share in granularity_share.items()},
        "persistence_test_rmse": persistence_rmse, "country_mean_test_rmse": baselines["country_mean"]["test"]["rmse"],
        "persistence_group_kfold_rmse": baselines["persistence"]["group_kfold"]["rmse"],
        "preferred": {"specification": preferred_specification, "feature_set": preferred_feature_set,
                      "model": preferred_model, "description": describe(preferred_key),
                      "test": preferred_entry["test"], "group_kfold": preferred_entry["group_kfold"],
                      "parameters": preferred_entry["parameters"], "selection_sentence": selection["selection_sentence"],
                      "runner_up": describe(selection["runner_up"]),
                      "runner_up_test_rmse": results[selection["runner_up"]]["test"]["rmse"],
                      "forest_seed_spread": seed_spread,
                      "test_rmse_vs_persistence_pct": 100 * (preferred_entry["test"]["rmse"] / persistence_rmse - 1)},
        "ai_oja_effect": effect,
        "forecast_2026": forecast_facts,
        "error_direction": error_direction.set_index("model").to_dict(orient="index"),
    }
    (TABLES_DIR / "stage2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_section("SUMMARY OF STAGE 2")
    print(f"  Adding AI and OJA features: test RMSE lower in {effect['test_rmse_lower']}, unchanged in "
          f"{effect['test_rmse_unchanged']} and higher in {effect['test_rmse_higher']} of {effect['combinations']} "
          f"combinations (reliably lower in {effect['reliable_improvements']}), mean change "
          f"{effect['mean_change_test_rmse']:+.3f} points (range {effect['min_change_test_rmse']:+.3f} to "
          f"{effect['max_change_test_rmse']:+.3f}); GroupKFold RMSE lower in {effect['group_kfold_lower']}, unchanged in "
          f"{effect['group_kfold_unchanged']}, higher in {effect['group_kfold_higher']}, mean change "
          f"{effect['mean_change_group_kfold_rmse']:+.3f}")
    print(f"  {selection['selection_sentence']}")
    print("  saved outputs/tables/stage2_summary.json")


if __name__ == "__main__":
    main()
