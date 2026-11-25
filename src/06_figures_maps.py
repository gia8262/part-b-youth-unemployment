"""Step 6: maps for the report and the deck, and the optional Adzuna junior-ads figure.

Reads
    data/processed/region_year_indicators.csv          observed youth unemployment 2025
    data/processed/nuts_lookup.csv                     region names
    outputs/tables/tab_28_stage1_test_predictions.csv  test residuals of the preferred Stage 1 model
    outputs/tables/tab_34_forecast_2026_by_region.csv  forward prediction for 2026
    outputs/tables/stage1_summary.json, stage2_summary.json, panel_summary.json
    data/raw/NUTS_RG_20M_2024_4326_LEVL_2.geojson      region boundaries
    .env (optional)                                    ADZUNA_APP_ID, ADZUNA_APP_KEY
    data/raw/lfst_r_lfu3rt.csv, demo_r_pjangrp3.csv    only for the optional Adzuna figure

Writes (outputs/figures/, with captions in captions.md)
    fig_14_map_stage1_test_residuals          where the preferred Stage 1 model under- and over-predicts
    fig_15_map_prediction_2026                predicted youth unemployment rate 2026 (deck)
    fig_16_maps_observed_2025_predicted_2026  observed 2025, predicted 2026 and the predicted change

Writes only if Adzuna credentials are present in .env
    data/raw/adzuna_geodata_<country>_<date>.json     raw API responses of the snapshot
    outputs/tables/tab_35_adzuna_junior_ads           matched regions and ads per 1,000 young residents
    outputs/figures/fig_17_junior_ads_vs_youth_unemployment

The map of the observed 2025 target on its own is fig_02 (03_descriptives.py); here it is
redrawn next to the 2026 prediction on the same colour scale so the two can be compared.

Run from the repository root:  python src/06_figures_maps.py
"""

from __future__ import annotations

import json
import os
import time
import unicodedata
from datetime import date

import pandas as pd

from modelling import MODEL_LABELS
from utils import (
    COLOR_BLUE,
    COLOR_TEXT_MUTED,
    DIVERGING_BLUE_RED_MAP,
    FIGURES_DIR,
    FORECAST_TARGET_YEAR,
    MAP_INSET_NOTE,
    MAX_CARRY_FORWARD_YEARS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPO_ROOT,
    SEQUENTIAL_BLUES,
    SOURCE_NOTE_MAP,
    STAGE2_EXTRA_FEATURES,
    STRUCTURAL_FEATURES,
    TABLES_DIR,
    TARGET_COLUMN,
    YOUTH_UNEMPLOYMENT_MAP_BREAKS,
    apply_plot_style,
    in_sentence,
    join_names,
    plot_nuts2_choropleth,
    print_section,
    read_raw_dataset_long,
    require_file,
    save_figure,
    save_table,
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
        f"{'above' if row['mean_change_points'] > 0 else 'below'} the previous one, so the predictions for the "
        f"{row['regions']} regions of {row['country_name']} rest on a figure that is not comparable with earlier years. "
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
# Optional: Adzuna junior-ads snapshot (descriptive only, never a model input)
# --------------------------------------------------------------------------- #
# Adzuna's top-level regions are NUTS 2 for AT, ES, IT, NL and (roughly) PL and NUTS 1 for
# DE, FR and BE. NUTS 1 names are listed here; NUTS 2 names come from nuts_lookup.csv.
ADZUNA_COUNTRIES = {"at": "AT", "be": "BE", "de": "DE", "es": "ES", "fr": "FR", "it": "IT", "nl": "NL", "pl": "PL"}
ADZUNA_NUTS1_NAMES = {
    "DE1": ["Baden-Württemberg"], "DE2": ["Bayern", "Bavaria"], "DE3": ["Berlin"], "DE4": ["Brandenburg"],
    "DE5": ["Bremen"], "DE6": ["Hamburg"], "DE7": ["Hessen", "Hesse"], "DE8": ["Mecklenburg-Vorpommern"],
    "DE9": ["Niedersachsen", "Lower Saxony"], "DEA": ["Nordrhein-Westfalen", "North Rhine-Westphalia"],
    "DEB": ["Rheinland-Pfalz", "Rhineland-Palatinate"], "DEC": ["Saarland"], "DED": ["Sachsen", "Saxony"],
    "DEE": ["Sachsen-Anhalt", "Saxony-Anhalt"], "DEF": ["Schleswig-Holstein"], "DEG": ["Thüringen", "Thuringia"],
    "FR1": ["Île-de-France", "Ile-de-France"], "FRB": ["Centre-Val de Loire"], "FRC": ["Bourgogne-Franche-Comté"],
    "FRD": ["Normandie"], "FRE": ["Hauts-de-France"], "FRF": ["Grand Est"], "FRG": ["Pays de la Loire"],
    "FRH": ["Bretagne"], "FRI": ["Nouvelle-Aquitaine"], "FRJ": ["Occitanie"], "FRK": ["Auvergne-Rhône-Alpes"],
    "FRL": ["Provence-Alpes-Côte d'Azur"], "FRM": ["Corse"],
    "BE1": ["Bruxelles", "Brussels", "Brussel", "Région de Bruxelles-Capitale"],
    "BE2": ["Vlaanderen", "Flandre", "Flanders", "Vlaams Gewest"], "BE3": ["Wallonie", "Wallonia", "Région wallonne"],
}
ADZUNA_SECONDS_BETWEEN_CALLS = 3     # free tier allows 25 calls per minute; this script makes 16
ADZUNA_MINIMUM_MATCHED_REGIONS = 30  # below this the figure is not drawn


def normalise_name(name: str) -> str:
    """Lower-case a region name and strip accents and punctuation, for exact matching."""
    without_accents = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    return "".join(character for character in without_accents.lower() if character.isalnum())


def fetch_adzuna_junior_ads(app_id: str, app_key: str) -> pd.DataFrame:
    """Call the official Adzuna API (never a scraper) and return one row per region.

    Two calls per country: /geodata?what=junior gives live ads matching 'junior' by
    top-level region, /search/1?what=junior gives the national total. The raw responses
    are cached in data/raw/ with the snapshot date.
    """
    import requests

    snapshot_date = date.today().isoformat()
    region_rows = []
    for adzuna_country, country in ADZUNA_COUNTRIES.items():
        base_url = f"https://api.adzuna.com/v1/api/jobs/{adzuna_country}"
        credentials = {"app_id": app_id, "app_key": app_key, "what": "junior", "content-type": "application/json"}
        geodata = requests.get(f"{base_url}/geodata", params=credentials, timeout=60)
        geodata.raise_for_status()
        time.sleep(ADZUNA_SECONDS_BETWEEN_CALLS)
        search = requests.get(f"{base_url}/search/1", params={**credentials, "results_per_page": 1}, timeout=60)
        search.raise_for_status()
        time.sleep(ADZUNA_SECONDS_BETWEEN_CALLS)
        (RAW_DATA_DIR / f"adzuna_geodata_{adzuna_country}_{snapshot_date}.json").write_text(geodata.text, encoding="utf-8")
        national_total = search.json().get("count")
        for location in geodata.json().get("locations", []):
            area = location.get("location", {}).get("area", [])
            if len(area) >= 2:   # [country, region]; deeper levels are not requested
                region_rows.append({"country": country, "adzuna_region": area[1], "junior_ads": location.get("count"),
                                    "junior_ads_national_total": national_total, "snapshot_date": snapshot_date})
    return pd.DataFrame(region_rows)


def junior_ads_figure(adzuna_regions: pd.DataFrame, lookup: pd.DataFrame) -> None:
    """Match Adzuna regions to NUTS codes by exact (accent-insensitive) name and draw fig_17.

    A name that does not match is reported and left out; nothing is guessed.
    """
    name_to_code = {(row.country, normalise_name(row.name)): row.code for row in lookup.itertuples()}
    for code, names in ADZUNA_NUTS1_NAMES.items():
        for name in names:
            name_to_code[(code[:2], normalise_name(name))] = code
    adzuna_regions = adzuna_regions.copy()
    adzuna_regions["geo"] = [name_to_code.get((row.country, normalise_name(row.adzuna_region)))
                             for row in adzuna_regions.itertuples()]
    unmatched = adzuna_regions[adzuna_regions["geo"].isna()]
    matched = adzuna_regions.dropna(subset=["geo"]).copy()
    print(f"  Adzuna regions returned: {len(adzuna_regions)}; matched to a NUTS code: {len(matched)}; "
          f"not matched: {len(unmatched)}")
    if len(unmatched):
        print("  not matched (left out, add the name to ADZUNA_NUTS1_NAMES or check the NUTS 2 name): "
              + ", ".join(f"{row.country}: {row.adzuna_region}" for row in unmatched.itertuples()))

    # Youth unemployment 2025 and population aged 15-29 at the level of each matched region
    # (NUTS 1 or NUTS 2), straight from the cached Eurostat pulls.
    unemployment = read_raw_dataset_long("lfst_r_lfu3rt")
    unemployment = unemployment[(unemployment["age"] == "Y15-29") & (unemployment["period"] == str(OBSERVED_YEAR))]
    population = read_raw_dataset_long("demo_r_pjangrp3")
    population = population[population["age"].isin(["Y15-19", "Y20-24", "Y25-29"]) & (population["period"] == str(OBSERVED_YEAR))]
    matched["youth_unemp_rate_2025"] = matched["geo"].map(unemployment.set_index("geo")["value"])
    matched["population_15_29"] = matched["geo"].map(population.groupby("geo")["value"].sum())
    matched["junior_ads_per_1000_young"] = 1000 * matched["junior_ads"] / matched["population_15_29"]
    save_table(matched, "tab_35_adzuna_junior_ads", float_format="%.3f")
    usable = matched.dropna(subset=["youth_unemp_rate_2025", "junior_ads_per_1000_young"])
    if len(usable) < ADZUNA_MINIMUM_MATCHED_REGIONS:
        print(f"  fig_17 not drawn: only {len(usable)} regions have both values "
              f"(minimum {ADZUNA_MINIMUM_MATCHED_REGIONS}).")
        return

    figure, axis = plt.subplots(figsize=(7.4, 5.2))
    axis.scatter(usable["junior_ads_per_1000_young"], usable["youth_unemp_rate_2025"], s=34, color=COLOR_BLUE,
                 edgecolor="white", linewidth=0.6)
    for row in usable.nlargest(5, "junior_ads_per_1000_young").itertuples():
        axis.annotate(f"{row.adzuna_region} ({row.country})", (row.junior_ads_per_1000_young, row.youth_unemp_rate_2025),
                      xytext=(5, 4), textcoords="offset points", fontsize=7.5, color=COLOR_TEXT_MUTED)
    axis.set_xlabel("Live online ads matching 'junior' per 1,000 residents aged 15-29")
    axis.set_ylabel(f"Youth unemployment rate 15-29, %, {OBSERVED_YEAR}")
    axis.set_title("Junior job ads and youth unemployment")
    snapshot = usable["snapshot_date"].iloc[0]
    save_figure(figure, "fig_17_junior_ads_vs_youth_unemployment",
                source_note=f"Job ad counts: Jobs by Adzuna (https://www.adzuna.com), API snapshot of {snapshot}. "
                            "Unemployment and population: Eurostat.")
    correlation = usable[["junior_ads_per_1000_young", "youth_unemp_rate_2025"]].corr().iloc[0, 1]
    write_caption(
        "fig_17_junior_ads_vs_youth_unemployment",
        "Junior job ads per 1,000 young residents vs youth unemployment (Adzuna snapshot)",
        f"""Each point is one of {len(usable)} regions in {usable['country'].nunique()} countries covered by Adzuna
        (NUTS 2 for Austria, Spain, Italy, the Netherlands and Poland; NUTS 1 for Germany, France and Belgium). The
        horizontal axis is the number of live online ads matching the word 'junior' on {snapshot} per 1,000
        residents aged 15-29; the vertical axis is the {OBSERVED_YEAR} youth unemployment rate. The correlation is
        {correlation:.2f}. This is a single snapshot taken after the unemployment figures, so it is descriptive
        only and enters no model; ad counts depend on how widely the word 'junior' is used in each language and on
        Adzuna's coverage of each country. Job ad counts: Jobs by Adzuna.""",
    )


def optional_adzuna_step(lookup: pd.DataFrame) -> None:
    """Run the Adzuna figure only when Adzuna API credentials are in .env."""
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        print("  skipped: no ADZUNA_APP_ID / ADZUNA_APP_KEY in .env. Copy .env.example to .env and add a free key "
              "from https://developer.adzuna.com to produce fig_17. Nothing else depends on it.")
        return
    try:
        junior_ads_figure(fetch_adzuna_junior_ads(app_id, app_key), lookup)
    except Exception as error:  # noqa: BLE001 - an optional add-on must never break the maps
        # Only the error type and the HTTP status are printed: the message of a failed request
        # contains the full URL, and the URL contains the API key.
        status = getattr(getattr(error, "response", None), "status_code", None)
        print(f"  Adzuna step failed ({type(error).__name__}" + (f", HTTP status {status}" if status else "")
              + "). The maps above are not affected.")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def read_summary(file_name: str, written_by: str) -> dict:
    """Read one of the JSON summaries in outputs/tables/."""
    return json.loads(require_file(TABLES_DIR / file_name, written_by).read_text(encoding="utf-8"))


def main() -> None:
    """Draw the three maps with their captions, then the Adzuna figure if a key is present."""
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

    print_section("OPTIONAL: ADZUNA JUNIOR-ADS FIGURE")
    optional_adzuna_step(lookup)
    print(f"\nFigures are in {FIGURES_DIR.relative_to(REPO_ROOT)}/, captions in captions.md")


if __name__ == "__main__":
    main()
