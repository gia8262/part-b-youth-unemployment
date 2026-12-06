"""Step 6: maps for the report and the deck.

Reads
    data/processed/region_year_indicators.csv          observed youth unemployment 2025
    data/processed/nuts_lookup.csv                     region names
    outputs/tables/tab_28_stage1_test_predictions.csv  test residuals of the preferred Stage 1 model
    outputs/tables/tab_34_forecast_2026_by_region.csv  forward prediction for 2026
    outputs/summaries/stage1_summary.json, stage2_summary.json, panel_summary.json
    data/raw/NUTS_RG_20M_2024_4326_LEVL_2.geojson      region boundaries

Writes (outputs/figures/, with captions in captions.md)
    fig_14_map_stage1_test_residuals          where the preferred Stage 1 model under- and over-predicts
    fig_15_map_prediction_2026                predicted youth unemployment rate 2026 (deck)
    fig_16_maps_observed_2025_predicted_2026  observed 2025, predicted 2026 and the predicted change

The map of the observed 2025 target on its own is fig_02 (03_descriptives.py); here it is
redrawn next to the 2026 prediction on the same colour scale so the two can be compared.

Run from the repository root:  python src/06_figures_maps.py
"""

from __future__ import annotations

import json

import pandas as pd

from modelling import MODEL_LABELS
from utils import (
    DIVERGING_BLUE_RED_MAP,
    FIGURES_DIR,
    FORECAST_TARGET_YEAR,
    MAP_INSET_NOTE,
    MAX_CARRY_FORWARD_YEARS,
    PROCESSED_DATA_DIR,
    REPO_ROOT,
    SEQUENTIAL_BLUES,
    SOURCE_NOTE_MAP,
    STAGE2_EXTRA_FEATURES,
    STRUCTURAL_FEATURES,
    SUMMARIES_DIR,
    TABLES_DIR,
    TARGET_COLUMN,
    YOUTH_UNEMPLOYMENT_MAP_BREAKS,
    apply_plot_style,
    in_sentence,
    join_names,
    plot_nuts2_choropleth,
    print_section,
    require_file,
    save_figure,
    write_caption,
)

apply_plot_style()
import matplotlib.pyplot as plt  # noqa: E402  (imported after the backend is set)

FORECAST_YEAR = FORECAST_TARGET_YEAR          # 2026
OBSERVED_YEAR = FORECAST_YEAR - 1             # latest year with published rates
RATE_CLASS_BREAKS = YOUTH_UNEMPLOYMENT_MAP_BREAKS   # same classes as fig_02
RESIDUAL_CLASS_BREAKS = [-5, -3, -1, 1, 3, 5]
RESIDUAL_CLASS_LABELS = [
    "over-predicted by more than 5", "over-predicted by 3 to 5", "over-predicted by 1 to 3", "within 1 point",
    "under-predicted by 1 to 3", "under-predicted by 3 to 5", "under-predicted by more than 5",
]
CHANGE_CLASS_BREAKS = [-3, -1.5, -0.5, 0.5, 1.5, 3]
CHANGE_CLASS_LABELS = [
    "fall of more than 3", "fall of 1.5 to 3", "fall of 0.5 to 1.5", "change below 0.5",
    "rise of 0.5 to 1.5", "rise of 1.5 to 3", "rise of more than 3",
]


def plain_model_description(preferred: dict) -> str:
    """The preferred Stage 2 model in words a reader of the deck understands,
    e.g. 'random forest using last year's rate, 21 regional indicators and the country'."""
    indicators = len(STRUCTURAL_FEATURES) + (len(STAGE2_EXTRA_FEATURES) if preferred["feature_set"] == "with_ai_oja" else 0)
    last_year = "last year's rate, " if preferred["specification"] == "autoregressive" else ""
    return f"{in_sentence(MODEL_LABELS[preferred['model']])} using {last_year}{indicators} regional indicators and the country"


# --------------------------------------------------------------------------- #
# Maps
# --------------------------------------------------------------------------- #
def map_test_residuals(predictions: pd.DataFrame, stage1_summary: dict, region_names: pd.Series,
                       country_names: pd.Series) -> None:
    """fig_14: mean test residual (2024-2025) of the preferred Stage 1 model per region."""
    mean_residual = predictions.groupby("geo")["preferred_residual"].mean()
    preferred = stage1_summary["preferred_overall"]
    figure, axis = plt.subplots(figsize=(7.6, 7.4))
    plot_nuts2_choropleth(axis, mean_residual, RESIDUAL_CLASS_BREAKS, DIVERGING_BLUE_RED_MAP,
                          "Actual minus predicted,\npercentage points", class_labels=RESIDUAL_CLASS_LABELS,
                          no_data_label="not in the test set\n(no published value)")
    axis.set_title(f"Test errors {predictions['year'].min()}-{predictions['year'].max()} of the preferred Stage 1 model\n"
                   f"({preferred['model_label']}, {preferred['specification']} specification; mean of the test years)")
    save_figure(figure, "fig_14_map_stage1_test_residuals", source_note=SOURCE_NOTE_MAP)

    under = mean_residual[mean_residual > 1]
    over = mean_residual[mean_residual < -1]
    by_country = mean_residual.groupby(mean_residual.index.str[:2]).agg(["mean", "size"])
    by_country = by_country[by_country["size"] >= 3].sort_values("mean")
    largest_under, largest_over = mean_residual.nlargest(3), mean_residual.nsmallest(3)
    write_caption(
        "fig_14_map_stage1_test_residuals",
        "Map of the test-set errors of the preferred Stage 1 model",
        f"""The map shows, for each of the {len(mean_residual)} regions in the test set, the actual youth
        unemployment rate minus the prediction of the preferred Stage 1 model ({in_sentence(preferred['model_label'])},
        {preferred['specification']} specification), averaged over the test years. Red regions were under-predicted
        (the situation was worse than predicted, the costly error for a funder), blue regions over-predicted.
        {len(under)} regions are under-predicted by more than 1 point on average and {len(over)} over-predicted by
        more than 1 point; {len(mean_residual) - len(under) - len(over)} are within 1 point. The largest
        under-predictions are in
        {join_names([f"{region_names[code]} ({code}, {value:+.1f})" for code, value in largest_under.items()])} and
        the largest over-predictions in
        {join_names([f"{region_names[code]} ({code}, {value:+.1f})" for code, value in largest_over.items()])}. Among
        countries with at least three regions in the test set, the mean error is highest in
        {country_names[by_country.index[-1]]} ({by_country['mean'].iloc[-1]:+.2f} points) and lowest in
        {country_names[by_country.index[0]]} ({by_country['mean'].iloc[0]:+.2f}). Hatched regions have no published
        value in the test years and therefore no test error. {MAP_INSET_NOTE}""",
    )


def map_prediction(forecast: pd.DataFrame, stage2_summary: dict, panel_summary: dict) -> None:
    """fig_15: predicted youth unemployment rate 2026, the stakeholder-facing map."""
    preferred, info = stage2_summary["preferred"], stage2_summary["forecast_2026"]
    prediction = forecast.set_index("geo")["predicted_2026"]
    figure, axis = plt.subplots(figsize=(7.6, 7.4))
    plot_nuts2_choropleth(axis, prediction, RATE_CLASS_BREAKS, SEQUENTIAL_BLUES,
                          f"Predicted youth unemployment\nrate 15-29 in {FORECAST_YEAR}, %", no_data_label="no prediction")
    axis.set_title(f"Predicted youth unemployment rate (15-29) by NUTS 2 region, {FORECAST_YEAR}\n"
                   f"(model: {plain_model_description(preferred)})")
    save_figure(figure, "fig_15_map_prediction_2026", source_note=SOURCE_NOTE_MAP)

    predicted = forecast.dropna(subset=["predicted_2026"])
    top = predicted.nlargest(5, "predicted_2026")
    not_predicted = info.get("regions_without_prediction", [])
    not_predicted_sentence = ""
    if not_predicted:
        not_predicted_sentence = (f"{join_names(not_predicted)} {'has' if len(not_predicted) == 1 else 'have'} no prediction "
                                  "(hatched): Eurostat has published no total unemployment rate for "
                                  f"{'it' if len(not_predicted) == 1 else 'them'} in "
                                  f"{OBSERVED_YEAR - MAX_CARRY_FORWARD_YEARS}-{OBSERVED_YEAR}, and that predictor is never "
                                  "filled in from other regions. ")
    fallback = predicted[predicted["model_used"].str.contains("fallback")]
    fallback_sentence = ""
    if len(fallback):
        fallback_sentence = (f"For the {len(fallback)} regions without a published {OBSERVED_YEAR} rate the prediction comes "
                             "from the same model without last year's rate. ")
    above_20 = predicted[predicted["predicted_2026"] >= 20]
    above_20_by_country = above_20["country_name"].value_counts()

    # Features of the latest year that are not published yet (the published figure is in PPS, not in logs).
    carried_forward = [label.replace(" (log PPS)", "") for label in info.get("features_carried_forward", [])]
    carried_sentence = ""
    if carried_forward:
        one = len(carried_forward) == 1
        carried_sentence = (f"{join_names(carried_forward)} for {OBSERVED_YEAR} {'is' if one else 'are'} not published yet and "
                            f"{'was' if one else 'were'} carried forward from the latest available year. ")
    break_sentence = "".join(
        f"The {row['year']} figure for {in_sentence(row['label'])} in {row['country_name']} carries Eurostat's "
        f"break-in-series flag and lies {abs(row['mean_change_points']):.0f} points "
        f"{'above' if row['mean_change_points'] > 0 else 'below'} the previous one, so the predictions for "
        f"{row['country_name']} rest on a figure that is not comparable with earlier years ({row['regions']} regions "
        "carry it directly; a region without its own value takes their median). "
        for row in panel_summary["series_breaks_in_latest_feature_year"] if row["notable"])

    # The band is proportional to the prediction: its width in points for a typical region and for the highest rate.
    band_half_width = (predicted["interval_high"] - predicted["interval_low"]) / 2
    by_flag = info["band_coverage_by_flag"]
    coverage_pct = 100 * info["interval_coverage"]
    flag_sentence = (f"For test values that carry Eurostat's low-reliability flag the band held "
                     f"{by_flag['flagged_inside_pct']:.0f}%, for the others {by_flag['unflagged_inside_pct']:.0f}%"
                     + ("; it is too narrow for small regions. " if by_flag["flagged_inside_pct"] < coverage_pct - 5 else ". "))
    test_error = preferred["test"]
    write_caption(
        "fig_15_map_prediction_2026",
        f"Forward prediction: youth unemployment rate (15-29) in {FORECAST_YEAR} by NUTS 2 region",
        f"""The map applies the preferred Stage 2 model ({plain_model_description(preferred)}), refitted on target years
        {OBSERVED_YEAR - 1}-{OBSERVED_YEAR}, to the {OBSERVED_YEAR} values of the features. It covers {len(predicted)} of
        the {len(forecast)} EU27 NUTS 2 regions. {not_predicted_sentence}{fallback_sentence}The
        predicted rate has a mean of {info['mean']:.1f}% and a median of {info['median']:.1f}% and ranges from
        {info['min']:.1f}% to {info['max']:.1f}%. {len(above_20)} regions are predicted at 20% or more
        ({join_names([f"{count} in {country}" for country, count in above_20_by_country.items()])}); the
        five highest are {join_names([f"{row.region_name} ({row.geo}, {row.predicted_2026:.1f}%)" for row in top.itertuples()])}.
        On the {OBSERVED_YEAR} test year this model had an RMSE of {test_error['rmse']:.2f} points and a mean absolute
        error of {test_error['mae']:.2f}. {coverage_pct:.0f}% of the test values lay between
        {100 * (info['band_low_factor'] - 1):+.0f}% and {100 * (info['band_high_factor'] - 1):+.0f}% of the prediction,
        which is about {band_half_width.median():.1f} points either side for a typical region and about
        {band_half_width.max():.0f} for the highest rate, so differences between neighbouring colour classes are
        often within the error margin. {flag_sentence}{carried_sentence}{break_sentence}{MAP_INSET_NOTE}""",
    )


def maps_observed_and_predicted(region_year: pd.DataFrame, forecast: pd.DataFrame) -> None:
    """fig_16: observed 2025, predicted 2026 and predicted change, on shared colour scales."""
    observed = region_year[region_year["year"] == OBSERVED_YEAR].set_index("geo")[TARGET_COLUMN]
    prediction = forecast.set_index("geo")["predicted_2026"]
    change = forecast.set_index("geo")["predicted_change_from_2025"]

    figure, axes = plt.subplots(1, 3, figsize=(18, 6.6))
    plot_nuts2_choropleth(axes[0], observed, RATE_CLASS_BREAKS, SEQUENTIAL_BLUES, "Rate 15-29, %",
                          no_data_label="not published")
    axes[0].set_title(f"Observed {OBSERVED_YEAR}")
    plot_nuts2_choropleth(axes[1], prediction, RATE_CLASS_BREAKS, SEQUENTIAL_BLUES, "Rate 15-29, %",
                          no_data_label="no prediction")
    axes[1].set_title(f"Predicted {FORECAST_YEAR}")
    plot_nuts2_choropleth(axes[2], change, CHANGE_CLASS_BREAKS, DIVERGING_BLUE_RED_MAP, "Percentage points",
                          class_labels=CHANGE_CLASS_LABELS, no_data_label=f"no {OBSERVED_YEAR} value")
    axes[2].set_title(f"Predicted change {OBSERVED_YEAR} to {FORECAST_YEAR}")
    figure.tight_layout()
    save_figure(figure, "fig_16_maps_observed_2025_predicted_2026", source_note=SOURCE_NOTE_MAP)

    with_change = forecast.dropna(subset=["predicted_change_from_2025"])
    rising = with_change[with_change["predicted_change_from_2025"] > 0.5]
    falling = with_change[with_change["predicted_change_from_2025"] < -0.5]
    largest_rise = with_change.nlargest(3, "predicted_change_from_2025")
    largest_fall = with_change.nsmallest(3, "predicted_change_from_2025")
    # Regression to the mean: do high-rate regions get predicted falls and low-rate regions rises?
    level_change_correlation = with_change[["observed_2025", "predicted_change_from_2025"]].corr().iloc[0, 1]
    write_caption(
        "fig_16_maps_observed_2025_predicted_2026",
        f"Observed {OBSERVED_YEAR}, predicted {FORECAST_YEAR} and the predicted change",
        f"""The first two maps use the same colour classes, so a region that changes colour is predicted to move to
        another class. The geography barely changes: for the {len(with_change)} regions with a published
        {OBSERVED_YEAR} rate the correlation between the observed {OBSERVED_YEAR} and predicted {FORECAST_YEAR} rate is
        {with_change[['observed_2025', 'predicted_2026']].corr().iloc[0, 1]:.2f} and the mean predicted change is
        {with_change['predicted_change_from_2025'].mean():+.2f} points. {len(rising)} regions are predicted to rise
        by more than 0.5 points and {len(falling)} to fall by more than 0.5. The largest predicted rises are in
        {join_names([f"{row.region_name} ({row.geo}, {row.predicted_change_from_2025:+.1f})" for row in largest_rise.itertuples()])}
        and the largest falls in
        {join_names([f"{row.region_name} ({row.geo}, {row.predicted_change_from_2025:+.1f})" for row in largest_fall.itertuples()])}.
        The predicted change is correlated {level_change_correlation:.2f} with the {OBSERVED_YEAR} level: the model
        pulls unusually high and unusually low rates back towards typical values, which is how a forecast smooths
        noisy survey estimates. A predicted fall in a small region with a very high {OBSERVED_YEAR} value therefore
        reflects this smoothing more than specific information about that region.""",
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def read_summary(file_name: str, written_by: str) -> dict:
    """Read one of the JSON summaries in outputs/summaries/."""
    return json.loads(require_file(SUMMARIES_DIR / file_name, written_by).read_text(encoding="utf-8"))


def main() -> None:
    """Draw the three maps with their captions."""
    region_year = pd.read_csv(require_file(PROCESSED_DATA_DIR / "region_year_indicators.csv", "02_build_panel.py"))
    lookup = pd.read_csv(require_file(PROCESSED_DATA_DIR / "nuts_lookup.csv", "02_build_panel.py"))
    predictions = pd.read_csv(require_file(TABLES_DIR / "tab_28_stage1_test_predictions.csv", "04_models_stage1.py"))
    forecast = pd.read_csv(require_file(TABLES_DIR / "tab_34_forecast_2026_by_region.csv", "05_models_stage2.py"))
    stage1_summary = read_summary("stage1_summary.json", "04_models_stage1.py")
    stage2_summary = read_summary("stage2_summary.json", "05_models_stage2.py")
    panel_summary = read_summary("panel_summary.json", "02_build_panel.py")
    region_names = lookup.set_index("code")["name"]
    country_names = lookup.drop_duplicates("country").set_index("country")["country_name"]

    print_section("MAPS")
    map_test_residuals(predictions, stage1_summary, region_names, country_names)
    map_prediction(forecast, stage2_summary, panel_summary)
    maps_observed_and_predicted(region_year, forecast)

    print(f"\nFigures are in {FIGURES_DIR.relative_to(REPO_ROOT)}/, captions in captions.md")


if __name__ == "__main__":
    main()
