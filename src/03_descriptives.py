"""Step 3: descriptive analysis of the modelling panels.

Reads
    data/processed/panel_stage1.csv, panel_stage2.csv   modelling panels
    data/processed/region_year_indicators.csv           same-year indicators (map, NEET check)
    data/processed/data_dictionary.csv                  missing shares before imputation
    data/processed/nuts_lookup.csv                      regions per country
    data/raw/NUTS_RG_20M_2024_4326_LEVL_2.geojson       region boundaries for the map

Writes (outputs/tables/)
    tab_11_sample_composition_by_country   regions, region-years and low-reliability share per country
    tab_12_sample_composition_by_year      region-years and low-reliability share per target year
    tab_13_descriptive_statistics          mean, sd, min, max, missing % of target and features
    tab_14_iqr_outliers                    values outside the 1.5 x IQR fences (inspected, not removed),
                                           with the skewness before and after the log transformation
    tab_15_correlation_with_target         correlation of each lagged feature with the target
    tab_16_high_feature_correlations       feature pairs with |r| >= 0.80 (multicollinearity)

Writes (outputs/summaries/)
    descriptives_summary.json              duplicate-key check and the key facts about the predictive problem

Writes (outputs/figures/, PNG 300 dpi)
    fig_01_target_distribution             histogram and boxplot by year
    fig_02_map_youth_unemployment_2025     NUTS 2 map of the target in 2025
    fig_03_correlation_heatmap             lagged features and target
    fig_04_ai_oja_vs_youth_unemployment    AI adoption 2024 and ICT job-ad share 2024 vs target 2025
    fig_05_feature_boxplots                standardised boxplots (outlier inspection)
    captions.md                            one paragraph of interpretation per figure

Every number quoted in a caption is computed in this script.

Run from the repository root:  python src/03_descriptives.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils import (
    AI_GRANULARITY_COLUMN,
    COLOR_BLUE,
    COLOR_GRID,
    COLOR_ORANGE,
    COLOR_TEXT,
    COLOR_TEXT_MUTED,
    COUNTRY_GROUP_COLORS,
    COUNTRY_GROUP_OF,
    COVID_TARGET_YEARS,
    DIVERGING_BLUE_RED,
    EU27_COUNTRY_NAMES,
    FEATURE_GROUP,
    LAGGED_TARGET_COLUMN,
    LATEST_TARGET_YEAR,
    MAP_INSET_NOTE,
    PROCESSED_DATA_DIR,
    ROBUSTNESS_TARGET_COLUMN,
    SEQUENTIAL_BLUES,
    SOURCE_NOTE_MAP,
    STAGE2_EXTRA_FEATURES,
    STRUCTURAL_FEATURES,
    TARGET_COLUMN,
    VERY_HIGH_RATE_PCT,
    YOUTH_UNEMPLOYMENT_MAP_BREAKS,
    apply_plot_style,
    feature_label,
    in_sentence,
    join_names,
    plot_nuts2_choropleth,
    print_section,
    require_file,
    save_figure,
    save_table,
    write_caption,
    write_summary,
)

apply_plot_style()
import matplotlib.pyplot as plt  # noqa: E402  (imported after the backend is set)
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

MAP_YEAR = LATEST_TARGET_YEAR   # the map and the AI scatter show the latest published year
# Country codes are written in ink, not in the series colour, except for this one strip of
# labels where a darker step of each group colour ties the code to its group.
COLOR_GROUP_TEXT = {
    "Southern Europe": "#a8431b",
    "Central and Eastern Europe": "#0e6e4d",
    "Northern and Western Europe": "#1c5cab",
}
HIGH_CORRELATION_THRESHOLD = 0.80
NEGLIGIBLE_CORRELATION = 0.10   # a within-country correlation below this is described as close to zero


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def sample_composition_tables(panel: pd.DataFrame, lookup: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample composition by country and by target year."""
    by_country = panel.groupby("country").agg(
        regions_in_panel=("geo", "nunique"),
        region_years=("geo", "size"),
        mean_youth_unemp_rate=(TARGET_COLUMN, "mean"),
        low_reliability_pct=("target_low_reliability", lambda flags: 100 * flags.mean()),
        series_break_pct=("target_series_break", lambda flags: 100 * flags.mean()),
    )
    by_country.insert(0, "nuts2_regions", lookup["country"].value_counts())
    by_country.insert(0, "country_name", lookup.drop_duplicates("country").set_index("country")["country_name"])
    # Coverage: published region-years as a share of all regions x 10 target years.
    by_country["coverage_pct"] = 100 * by_country["region_years"] / (by_country["nuts2_regions"] * panel["year"].nunique())
    total_row = pd.DataFrame({
        "country_name": "EU27 total", "nuts2_regions": len(lookup), "regions_in_panel": panel["geo"].nunique(),
        "region_years": len(panel), "mean_youth_unemp_rate": panel[TARGET_COLUMN].mean(),
        "low_reliability_pct": 100 * panel["target_low_reliability"].mean(),
        "series_break_pct": 100 * panel["target_series_break"].mean(),
        "coverage_pct": 100 * len(panel) / (len(lookup) * panel["year"].nunique()),
    }, index=["EU27"])
    by_country = pd.concat([by_country, total_row]).rename_axis("country").reset_index()

    by_year = panel.groupby("year").agg(
        region_years=("geo", "size"),
        with_lagged_target=(LAGGED_TARGET_COLUMN, lambda values: int(values.notna().sum())),
        mean_youth_unemp_rate=(TARGET_COLUMN, "mean"),
        median_youth_unemp_rate=(TARGET_COLUMN, "median"),
        sd_youth_unemp_rate=(TARGET_COLUMN, "std"),
        low_reliability_pct=("target_low_reliability", lambda flags: 100 * flags.mean()),
        series_break_pct=("target_series_break", lambda flags: 100 * flags.mean()),
    ).reset_index()
    return by_country, by_year


def descriptive_statistics(panel_stage1: pd.DataFrame, panel_stage2: pd.DataFrame,
                           data_dictionary: pd.DataFrame) -> pd.DataFrame:
    """Mean, sd, min, max and missing share of the target and every feature.

    For a feature the missing share is the share of region-years without a value before
    imputation; all of these cells are imputed, so the same number is the imputed share.
    """
    missing_before = data_dictionary.set_index("variable")["missing_before_imputation_pct"]

    def describe(panel: pd.DataFrame, column: str, panel_label: str, raw_scale: bool = False) -> dict:
        values = np.exp(panel[column]) if raw_scale else panel[column]
        label = feature_label(column)
        if raw_scale:
            label = label.replace(" (log PPS)", " (PPS)").replace(" (log)", "") + ", raw scale"
        return {
            "variable": column + (" (raw scale)" if raw_scale else ""),
            "label": label,
            "group": "target" if "youth_unemp" in column else FEATURE_GROUP.get(column, ""),
            "panel": panel_label, "n": int(values.notna().sum()),
            "mean": values.mean(), "sd": values.std(), "min": values.min(),
            "median": values.median(), "max": values.max(),
            # For the target columns this is the share missing in the panel (never imputed);
            # for features the share that was missing before imputation.
            "missing_before_imputation_pct": (100 * panel[column].isna().mean() if "youth_unemp" in column
                                              else missing_before.get(column, np.nan)),
        }

    rows = [describe(panel_stage1, TARGET_COLUMN, "stage 1"),
            describe(panel_stage1, LAGGED_TARGET_COLUMN, "stage 1"),
            describe(panel_stage1, ROBUSTNESS_TARGET_COLUMN, "stage 1")]
    for feature in STRUCTURAL_FEATURES:
        rows.append(describe(panel_stage1, feature, "stage 1"))
        if feature.startswith("log_"):
            rows.append(describe(panel_stage1, feature, "stage 1", raw_scale=True))
    rows.append(describe(panel_stage2, TARGET_COLUMN, "stage 2"))
    rows += [describe(panel_stage2, feature, "stage 2") for feature in STAGE2_EXTRA_FEATURES]
    return pd.DataFrame(rows)


def iqr_outlier_table(panel_stage1: pd.DataFrame, panel_stage2: pd.DataFrame) -> pd.DataFrame:
    """Outlier inspection: count values outside the 1.5 x IQR fences. Nothing is removed.

    For the three logged variables the table also gives the skewness on the raw scale: a long
    right tail is the reason for the log transformation.
    """
    rows = []
    columns = [(panel_stage1, TARGET_COLUMN)] + [(panel_stage1, f) for f in STRUCTURAL_FEATURES] \
        + [(panel_stage2, f) for f in STAGE2_EXTRA_FEATURES]
    for panel, column in columns:
        values = panel[column].dropna()
        first_quartile, third_quartile = values.quantile(0.25), values.quantile(0.75)
        interquartile_range = third_quartile - first_quartile
        # Rounded to nine decimals: the quartiles 7.2 and 18.4 give a fence of 35.199999999999996
        # in floating-point arithmetic, and a rate of exactly 35.2 would then count as above 35.2.
        lower_fence = round(first_quartile - 1.5 * interquartile_range, 9)
        upper_fence = round(third_quartile + 1.5 * interquartile_range, 9)
        below, above = int((values < lower_fence).sum()), int((values > upper_fence).sum())
        rows.append({
            "variable": column, "label": feature_label(column), "n": len(values),
            "q1": first_quartile, "q3": third_quartile, "lower_fence": lower_fence, "upper_fence": upper_fence,
            "n_below": below, "n_above": above, "outlier_pct": 100 * (below + above) / len(values),
            "skewness": values.skew(),
            "skewness_before_log": np.exp(values).skew() if column.startswith("log_") else np.nan,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def figure_target_distribution(panel: pd.DataFrame, by_year: pd.DataFrame) -> None:
    """fig_01: histogram of the target and boxplot by target year."""
    target = panel[TARGET_COLUMN]
    # 8.6 inches wide: the figure goes into the report, where a wider one would shrink too far.
    figure, (axis_hist, axis_box) = plt.subplots(1, 2, figsize=(8.6, 3.7), gridspec_kw={"width_ratios": [1, 1.5]})

    axis_hist.hist(target, bins=np.arange(0, target.max() + 2.5, 2.5), color=COLOR_BLUE, edgecolor="white", linewidth=0.8)
    axis_hist.set_ylim(0, axis_hist.get_ylim()[1] * 1.12)   # headroom for the two labels
    for statistic, value, text_offset in (("mean", target.mean(), 0.6), ("median", target.median(), -0.6)):
        axis_hist.axvline(value, color=COLOR_TEXT, linewidth=1)
        axis_hist.text(value + text_offset, axis_hist.get_ylim()[1] * 0.985, f"{statistic} {value:.1f}",
                       ha="left" if text_offset > 0 else "right", va="top", fontsize=8.5, color=COLOR_TEXT)
    axis_hist.set_title("Distribution across region-years")
    axis_hist.set_xlabel("Youth unemployment rate 15-29 (%)")
    axis_hist.set_ylabel("Region-years")
    axis_hist.grid(axis="x", visible=False)

    years = sorted(panel["year"].unique())
    axis_box.boxplot(
        [panel.loc[panel["year"] == year, TARGET_COLUMN] for year in years], positions=range(len(years)),
        widths=0.6, patch_artist=True, boxprops={"facecolor": "#cde2fb", "edgecolor": COLOR_BLUE, "linewidth": 1},
        medianprops={"color": COLOR_TEXT, "linewidth": 1.4}, whiskerprops={"color": COLOR_BLUE, "linewidth": 1},
        capprops={"color": COLOR_BLUE, "linewidth": 1},
        flierprops={"marker": "o", "markersize": 3, "markerfacecolor": COLOR_BLUE, "markeredgecolor": "none", "alpha": 0.45},
    )
    # Shade the two COVID target years, which get their own flag in the models.
    covid_positions = [years.index(year) for year in COVID_TARGET_YEARS]
    axis_box.set_ylim(0, target.max() * 1.14)   # headroom above the highest outlier for the label
    axis_box.axvspan(min(covid_positions) - 0.5, max(covid_positions) + 0.5, color=COLOR_GRID, alpha=0.6, zorder=0)
    axis_box.text(np.mean(covid_positions), axis_box.get_ylim()[1] * 0.985, "COVID years", ha="center", va="top",
                  fontsize=8.5, color=COLOR_TEXT_MUTED)
    axis_box.set_xticks(range(len(years)))
    axis_box.set_xticklabels([f"{year}\nn={count}" for year, count in zip(by_year["year"], by_year["region_years"])],
                             fontsize=7.5)
    axis_box.set_title("By target year")
    axis_box.set_ylabel("Youth unemployment rate 15-29 (%)")
    axis_box.grid(axis="x", visible=False)
    figure.tight_layout()
    save_figure(figure, "fig_01_target_distribution")

    first_year, last_year = by_year.iloc[0], by_year.iloc[-1]
    high_rows = panel[target > VERY_HIGH_RATE_PCT]
    high_by_country = high_rows["country_name"].value_counts()
    top_high_countries = high_by_country.head(3)
    covid_median = by_year.loc[by_year["year"].isin(COVID_TARGET_YEARS), "median_youth_unemp_rate"].max()
    pre_covid_median = by_year.loc[by_year["year"] == min(COVID_TARGET_YEARS) - 1, "median_youth_unemp_rate"].iloc[0]
    # Which countries lose most published regions between the first year and the thinnest year?
    thinnest_year = int(by_year.loc[by_year["region_years"].idxmin(), "year"])
    regions_first = panel[panel["year"] == first_year["year"]].groupby("country_name")["geo"].nunique()
    regions_thinnest = panel[panel["year"] == thinnest_year].groupby("country_name")["geo"].nunique()
    lost_regions = (regions_first - regions_thinnest.reindex(regions_first.index).fillna(0)).sort_values(ascending=False)
    break_share_by_year = 100 * panel.groupby("year")["target_series_break"].mean()
    break_year = int(break_share_by_year.idxmax())
    write_caption(
        "fig_01_target_distribution",
        "Distribution of the youth unemployment rate (15-29), Stage 1 panel",
        f"""The target is right-skewed: across {len(panel):,} region-years the mean is {target.mean():.1f}%
        and the median {target.median():.1f}% (skewness {target.skew():.2f}), with values from {target.min():.1f}% to
        {target.max():.1f}%. {100 * len(high_rows) / len(panel):.1f}% of region-years exceed {VERY_HIGH_RATE_PCT:.0f}%;
        {100 * top_high_countries.sum() / len(high_rows):.0f}% of those are in {join_names(list(top_high_countries.index))}.
        These are real values and are kept, and they are the cases where a prediction error is most
        costly for the stakeholder, which is why RMSE is the primary metric. Over time the distribution shifted
        down and narrowed: the median fell from {first_year['median_youth_unemp_rate']:.1f}% in
        {int(first_year['year'])} to {last_year['median_youth_unemp_rate']:.1f}% in {int(last_year['year'])} and the
        standard deviation from {first_year['sd_youth_unemp_rate']:.1f} to {last_year['sd_youth_unemp_rate']:.1f}
        points, with the median rising from {pre_covid_median:.1f}% in {min(COVID_TARGET_YEARS) - 1} to
        {covid_median:.1f}% in the COVID years. The number of published regions drops from
        {int(first_year['region_years'])} in {int(first_year['year'])} to {int(by_year['region_years'].min())} in
        {thinnest_year}, because Eurostat does not publish estimates below its reliability limit; the largest
        losses are in {lost_regions.index[0]} ({int(lost_regions.iloc[0])} regions fewer) and
        {lost_regions.index[1]} ({int(lost_regions.iloc[1])} fewer). In {break_year},
        {break_share_by_year[break_year]:.0f}% of the values carry Eurostat's break-in-series flag.""",
    )


def figure_target_map(region_year: pd.DataFrame, lookup: pd.DataFrame) -> None:
    """fig_02: NUTS 2 map of the target in the latest year."""
    latest = region_year[region_year["year"] == MAP_YEAR].set_index("geo")[TARGET_COLUMN]
    figure, axis = plt.subplots(figsize=(7.6, 7.4))
    plot_nuts2_choropleth(axis, latest, YOUTH_UNEMPLOYMENT_MAP_BREAKS, SEQUENTIAL_BLUES,
                          "Youth unemployment\nrate 15-29, %", no_data_label="not published")
    axis.set_title(f"Youth unemployment rate (15-29) by NUTS 2 region, {MAP_YEAR}")
    save_figure(figure, "fig_02_map_youth_unemployment_2025", source_note=SOURCE_NOTE_MAP)

    published = latest.dropna()
    names = lookup.set_index("code")["name"]
    country_names = lookup.drop_duplicates("country").set_index("country")["country_name"]
    highest, lowest = published.nlargest(3), published.nsmallest(3)
    by_country = published.groupby(published.index.str[:2])
    country_median = by_country.median().sort_values()
    country_gap = (by_country.max() - by_country.min()).sort_values(ascending=False)
    latest_flags = region_year[region_year["year"] == MAP_YEAR].set_index("geo")[f"{TARGET_COLUMN}_flag"].fillna("")
    not_published = latest.index[latest.isna()]
    flagged_unreliable = int(latest_flags[not_published].str.contains("u").sum())
    flag_share_text = ("all of them carry" if flagged_unreliable == len(not_published)
                       else f"{flagged_unreliable} of them carry")
    write_caption(
        "fig_02_map_youth_unemployment_2025",
        f"Youth unemployment rate (15-29) by NUTS 2 region, {MAP_YEAR}",
        f"""Of the {len(latest)} EU27 regions, {len(published)} have a published value for {MAP_YEAR}; the rate
        ranges from {published.min():.1f}% to {published.max():.1f}% (median {published.median():.1f}%). The
        country medians of the regional rates are highest in
        {join_names([f"{country_names[c]} ({v:.1f}%)" for c, v in country_median.iloc[::-1].head(3).items()])} and
        lowest in {join_names([f"{country_names[c]} ({v:.1f}%)" for c, v in country_median.head(3).items()])}. The
        highest regional rates are in
        {join_names([f"{names[code]} ({code}, {value:.1f}%)" for code, value in highest.items()])} and the lowest in
        {join_names([f"{names[code]} ({code}, {value:.1f}%)" for code, value in lowest.items()])}. Differences inside
        countries are large as well: the gap between the highest and the lowest region is
        {country_gap.iloc[0]:.1f} points in {country_names[country_gap.index[0]]} and {country_gap.iloc[1]:.1f}
        points in {country_names[country_gap.index[1]]}, which is why a regional rather than a national prediction
        is useful for targeting funds. The {len(not_published)} hatched regions have no published value
        ({flag_share_text} Eurostat's low-reliability flag). {MAP_INSET_NOTE}""",
    )


def figure_correlation_heatmap(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """fig_03: correlation matrix of the target, the lagged target and the lagged features."""
    columns = [TARGET_COLUMN, LAGGED_TARGET_COLUMN] + STRUCTURAL_FEATURES
    correlation = panel[columns].corr(method="pearson")
    labels = [feature_label(column) for column in columns]

    color_map = LinearSegmentedColormap.from_list("blue_grey_red", DIVERGING_BLUE_RED)
    figure, axis = plt.subplots(figsize=(11.5, 9.8))
    lower_triangle = correlation.where(np.tril(np.ones(correlation.shape, dtype=bool)))
    image = axis.imshow(lower_triangle, cmap=color_map, vmin=-1, vmax=1)
    axis.set_xticks(range(len(columns)))
    axis.set_xticklabels(labels, rotation=45, ha="right")
    axis.set_yticks(range(len(columns)))
    axis.set_yticklabels(labels)
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(False)
    # Print the coefficient in the target column and wherever two variables are strongly related.
    for row in range(len(columns)):
        for column in range(row):
            coefficient = correlation.iloc[row, column]
            if column == 0 or abs(coefficient) >= HIGH_CORRELATION_THRESHOLD:
                axis.text(column, row, f"{coefficient:.2f}", ha="center", va="center", fontsize=7,
                          color="white" if abs(coefficient) > 0.6 else COLOR_TEXT)
    color_bar = figure.colorbar(image, ax=axis, fraction=0.03, pad=0.02)
    color_bar.set_label("Pearson correlation")
    color_bar.outline.set_visible(False)
    axis.set_title("Correlation of the lag-1 features with the target and with each other\n"
                   f"(numbers shown for the target column and for pairs with |r| of {HIGH_CORRELATION_THRESHOLD:.2f} or more)")
    save_figure(figure, "fig_03_correlation_heatmap")

    with_target = pd.DataFrame({
        "feature": [LAGGED_TARGET_COLUMN] + STRUCTURAL_FEATURES,
        "label": [feature_label(c) for c in [LAGGED_TARGET_COLUMN] + STRUCTURAL_FEATURES],
        "group": ["autoregressive"] + [FEATURE_GROUP[c] for c in STRUCTURAL_FEATURES],
        "pearson_r": correlation.loc[[LAGGED_TARGET_COLUMN] + STRUCTURAL_FEATURES, TARGET_COLUMN].to_numpy(),
        "spearman_rho": panel[columns].corr(method="spearman").loc[
            [LAGGED_TARGET_COLUMN] + STRUCTURAL_FEATURES, TARGET_COLUMN].to_numpy(),
    }).sort_values("pearson_r", key=np.abs, ascending=False).reset_index(drop=True)

    feature_correlation = correlation.loc[STRUCTURAL_FEATURES, STRUCTURAL_FEATURES]
    high_pairs = [
        {"feature_a": feature_label(a), "feature_b": feature_label(b), "pearson_r": feature_correlation.loc[a, b]}
        for index, a in enumerate(STRUCTURAL_FEATURES) for b in STRUCTURAL_FEATURES[index + 1:]
        if abs(feature_correlation.loc[a, b]) >= HIGH_CORRELATION_THRESHOLD
    ]
    high_pairs = pd.DataFrame(high_pairs).sort_values("pearson_r", key=np.abs, ascending=False).reset_index(drop=True)

    structural_only = with_target[with_target["group"] != "autoregressive"]
    strongest_negative = structural_only[structural_only["pearson_r"] < 0].head(3)
    strongest_positive = structural_only[structural_only["pearson_r"] > 0].head(2)
    digital = structural_only[structural_only["group"] == "digital"]
    digital_columns = digital["feature"].tolist()
    digital_block = correlation.loc[digital_columns, digital_columns].to_numpy()
    mean_digital_intercorrelation = digital_block[np.triu_indices(len(digital_columns), k=1)].mean()
    mean_digital_gdp = correlation.loc[digital_columns, "log_gdp_pps_per_inhabitant_lag1"].mean()
    mean_digital_tertiary = correlation.loc[digital_columns, "tertiary_attainment_25_64_lag1"].mean()
    digital_sign_text = ("all negatively related to the target" if (digital["pearson_r"] < 0).all()
                         else "not uniformly related to the target")
    write_caption(
        "fig_03_correlation_heatmap",
        "Correlation of lag-1 features with the target",
        f"""Last year's youth unemployment rate is the strongest single correlate of this year's rate
        (r = {with_target.loc[with_target['feature'] == LAGGED_TARGET_COLUMN, 'pearson_r'].iloc[0]:.2f}), so
        persistence is a demanding baseline. Among the structural features the strongest positive correlates are
        {' and '.join(f"{in_sentence(row.label)} (r = {row.pearson_r:.2f})" for row in strongest_positive.itertuples())};
        the strongest negative ones are
        {join_names([f"{in_sentence(row.label)} (r = {row.pearson_r:.2f})" for row in strongest_negative.itertuples()])}.
        The lagged total unemployment rate carries almost the same information as the lagged target (r =
        {correlation.loc['unemp_rate_15_74_lag1', LAGGED_TARGET_COLUMN]:.2f} between the two), which matters when
        the structural and the autoregressive specifications are compared. The six digital-adoption indicators are
        {digital_sign_text} (r between {digital['pearson_r'].min():.2f} and {digital['pearson_r'].max():.2f}), but
        they overlap heavily: their average correlation is {mean_digital_intercorrelation:.2f} with each other,
        {mean_digital_gdp:.2f} with GDP per inhabitant and {mean_digital_tertiary:.2f} with tertiary attainment
        (25-64). In total {len(high_pairs)} feature pairs have |r| of {HIGH_CORRELATION_THRESHOLD:.2f} or more
        (tab_16). This multicollinearity is why the linear model is checked with VIF and complemented with LASSO
        and tree models, and why coefficients are read as associations, not causal effects.""",
    )
    return with_target, high_pairs


def figure_ai_oja_scatter(panel_stage2: pd.DataFrame) -> None:
    """fig_04: AI adoption (2024) and ICT job-ad share (2024) against the target in 2025."""
    latest = panel_stage2[panel_stage2["year"] == MAP_YEAR].copy()
    latest["country_group"] = latest["country"].map(COUNTRY_GROUP_OF)
    latest["ai_is_regional"] = latest[AI_GRANULARITY_COLUMN] == "NUTS2"

    figure, (axis_ai, axis_oja) = plt.subplots(1, 2, figsize=(12.5, 5.6), sharey=True)
    for axis, x_column in ((axis_ai, "ai_ent_share_lag1"), (axis_oja, "oja_ict_specialist_share_lag1")):
        for group, group_color in COUNTRY_GROUP_COLORS.items():
            in_group = latest[latest["country_group"] == group]
            if x_column == "ai_ent_share_lag1":
                # Filled marker: regional figure on AI adoption. Hollow marker: national or NUTS 1 figure.
                regional = in_group[in_group["ai_is_regional"]]
                parent_level = in_group[~in_group["ai_is_regional"]]
                axis.scatter(regional[x_column], regional[TARGET_COLUMN], s=30, color=group_color,
                             edgecolor="white", linewidth=0.6, zorder=3)
                axis.scatter(parent_level[x_column], parent_level[TARGET_COLUMN], s=24, facecolor="none",
                             edgecolor=group_color, linewidth=1.0, zorder=2)
            else:
                axis.scatter(in_group[x_column], in_group[TARGET_COLUMN], s=30, color=group_color,
                             edgecolor="white", linewidth=0.6, zorder=3)
        axis.set_xlabel(feature_label(x_column) + (", % of enterprises with 10+ employees, 2024"
                                                   if x_column == "ai_ent_share_lag1" else ", %, 2024"))
    axis_ai.set_ylabel(f"Youth unemployment rate 15-29, %, {MAP_YEAR}")

    # Name each country once, in a strip above the points of the AI panel: the code sits at
    # the country's median AI share (most countries are a vertical line because they report
    # one national figure). Codes that would collide are moved to the next row of the strip.
    highest_point = latest[TARGET_COLUMN].max()
    strip_base, row_height, minimum_gap = highest_point + 3.0, 1.9, 1.25
    country_positions = latest.groupby("country")["ai_ent_share_lag1"].median().sort_values()
    last_position_in_row = []
    for country, position in country_positions.items():
        strip_row = next((index for index, last in enumerate(last_position_in_row)
                          if position - last >= minimum_gap), len(last_position_in_row))
        if strip_row == len(last_position_in_row):
            last_position_in_row.append(position)
        else:
            last_position_in_row[strip_row] = position
        axis_ai.text(position, strip_base + strip_row * row_height, country, ha="center", va="bottom",
                     fontsize=7.5, color=COLOR_GROUP_TEXT[COUNTRY_GROUP_OF[country]])
    strip_top = strip_base + len(last_position_in_row) * row_height
    axis_ai.axhline(strip_base - 0.6, color=COLOR_GRID, linewidth=0.8)
    axis_ai.text(axis_ai.get_xlim()[1], strip_top + 0.2, "country codes, placed at each country's median AI share",
                 ha="right", va="bottom", fontsize=7.5, color=COLOR_TEXT_MUTED)
    axis_ai.set_ylim(0, strip_top + 2.2)

    # In the job-ad panel, ring the five regions with the largest ICT share and list them
    # in the empty corner (labels next to the points would overlap their neighbours).
    top_regions = latest.nlargest(5, "oja_ict_specialist_share_lag1")
    axis_oja.scatter(top_regions["oja_ict_specialist_share_lag1"], top_regions[TARGET_COLUMN], s=95,
                     facecolor="none", edgecolor=COLOR_TEXT, linewidth=1.0, zorder=4)
    top_region_lines = [f"{row.region_name} ({row.geo}): {row.oja_ict_specialist_share_lag1:.1f}%"
                        for row in top_regions.itertuples()]
    axis_oja.text(0.98, 0.97, "Largest ICT shares (ringed, from right to left)\n" + "\n".join(top_region_lines),
                  transform=axis_oja.transAxes, ha="right", va="top", fontsize=7.5, color=COLOR_TEXT_MUTED,
                  linespacing=1.45)

    axis_ai.set_title("Enterprise AI adoption")
    axis_oja.set_title("Digital labour demand")
    group_handles = [Line2D([], [], marker="o", linestyle="", markersize=6, markerfacecolor=color,
                            markeredgecolor="white", label=group) for group, color in COUNTRY_GROUP_COLORS.items()]
    level_handles = [
        Line2D([], [], marker="o", linestyle="", markersize=6, markerfacecolor=COLOR_TEXT_MUTED,
               markeredgecolor="white", label="AI adoption published for the region (NUTS 2)"),
        Line2D([], [], marker="o", linestyle="", markersize=6, markerfacecolor="none",
               markeredgecolor=COLOR_TEXT_MUTED, label="AI adoption published for the country or NUTS 1 only"),
    ]
    axis_ai.legend(handles=group_handles + level_handles, loc="center right")
    axis_oja.legend(handles=group_handles, loc="upper left")
    figure.tight_layout()
    save_figure(figure, "fig_04_ai_oja_vs_youth_unemployment")

    def correlation_between(rows: pd.DataFrame, x_column: str) -> float:
        return rows[[x_column, TARGET_COLUMN]].corr().iloc[0, 1]

    def within_country_correlation(rows: pd.DataFrame, x_column: str) -> float:
        """Correlation after removing country means (only countries with regional variation count)."""
        centred = rows[[x_column, TARGET_COLUMN]] - rows.groupby("country")[[x_column, TARGET_COLUMN]].transform("mean")
        return centred.corr().iloc[0, 1]

    regional_rows = latest[latest["ai_is_regional"]]
    multi_region_rows = regional_rows[regional_rows.groupby("country")["geo"].transform("size") > 1]
    ai_overall = correlation_between(latest, "ai_ent_share_lag1")
    oja_overall = correlation_between(latest, "oja_ict_specialist_share_lag1")
    ai_within = within_country_correlation(multi_region_rows, "ai_ent_share_lag1")
    oja_within = within_country_correlation(latest, "oja_ict_specialist_share_lag1")

    def describe_within(rows: pd.DataFrame, x_column: str, overall: float, within: float) -> str:
        """Words for how the within-country correlation compares with the overall one.

        A pattern inside countries is only called visible if it survives leaving out any one
        country; with few countries a single one can produce the whole correlation.
        """
        if abs(within) < NEGLIGIBLE_CORRELATION:
            return "close to zero, so the overall relationship reflects differences between countries"
        without_one_country = {country: within_country_correlation(rows[rows["country"] != country], x_column)
                               for country in sorted(rows["country"].unique())}
        most_influential = min(without_one_country, key=lambda country: abs(without_one_country[country]))
        weakest = without_one_country[most_influential]
        if abs(weakest) < NEGLIGIBLE_CORRELATION or np.sign(weakest) != np.sign(within):
            return (f"driven by one country: without {EU27_COUNTRY_NAMES[most_influential]} it is {weakest:.2f}, so there "
                    "is no stable pattern inside countries")
        stability = (f"(between {min(without_one_country.values()):.2f} and {max(without_one_country.values()):.2f} "
                     "when any one country is left out)")
        if abs(within) < 0.5 * abs(overall):
            return (f"weaker than the overall one {stability}, so much of the relationship reflects differences "
                    "between countries")
        return f"of similar or larger size than the overall one {stability}, so the relationship is also visible inside countries"

    write_caption(
        "fig_04_ai_oja_vs_youth_unemployment",
        f"Enterprise AI adoption (2024) and ICT-specialist share of online job ads (2024) vs youth unemployment in {MAP_YEAR}",
        f"""Across the {len(latest)} regions with a {MAP_YEAR} target, the correlation with youth unemployment is
        {ai_overall:.2f} for enterprise AI adoption and {oja_overall:.2f} for the ICT-specialist share of online job
        ads, both measured a year earlier. Only {len(regional_rows)} of the {len(latest)} points
        ({100 * len(regional_rows) / len(latest):.0f}%, filled markers) carry a figure on AI adoption that is published for the region itself; the
        hollow markers repeat a national or NUTS 1 value, which is why most countries appear as vertical lines.
        For those countries AI adoption can only separate countries, not regions. After removing country
        averages, the correlation for AI adoption is {ai_within:.2f} on the {len(multi_region_rows)} regions in
        {multi_region_rows['country'].nunique()} countries that publish AI adoption by region, which is
        {describe_within(multi_region_rows, 'ai_ent_share_lag1', ai_overall, ai_within)}
        (countries: {join_names(sorted(multi_region_rows['country'].unique()))}). For the job-ad share the within-country
        correlation is {oja_within:.2f}, which is
        {describe_within(latest, 'oja_ict_specialist_share_lag1', oja_overall, oja_within)}. The five largest
        job-ad shares (ringed) are in {join_names([f"{row.region_name} ({row.geo})" for row in top_regions.itertuples()])}.
        These are associations in one cross-section, not effects of AI. Colour shows the country group and the
        strip of codes names the countries, because 27 countries cannot be told apart by colour.""",
    )


def figure_feature_boxplots(panel_stage1: pd.DataFrame, panel_stage2: pd.DataFrame, outliers: pd.DataFrame) -> None:
    """fig_05: standardised boxplots of the target and all features (outlier inspection)."""
    columns = [(panel_stage1, TARGET_COLUMN)] + [(panel_stage1, f) for f in STRUCTURAL_FEATURES] \
        + [(panel_stage2, f) for f in STAGE2_EXTRA_FEATURES]
    standardised = [((panel[column] - panel[column].mean()) / panel[column].std()).dropna() for panel, column in columns]
    labels = [feature_label(column) for _, column in columns]

    figure, axis = plt.subplots(figsize=(9.5, 8.2))
    axis.boxplot(
        standardised[::-1], vert=False, widths=0.6, patch_artist=True,
        boxprops={"facecolor": "#cde2fb", "edgecolor": COLOR_BLUE, "linewidth": 1},
        medianprops={"color": COLOR_TEXT, "linewidth": 1.3}, whiskerprops={"color": COLOR_BLUE, "linewidth": 1},
        capprops={"color": COLOR_BLUE, "linewidth": 1},
        flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": COLOR_ORANGE, "markeredgecolor": "none", "alpha": 0.5},
    )
    axis.set_yticks(range(1, len(labels) + 1))
    axis.set_yticklabels(labels[::-1])
    axis.axvline(0, color=COLOR_TEXT_MUTED, linewidth=0.8)
    axis.set_xlabel("Standardised value (standard deviations from the mean)")
    axis.set_title("Boxplots of the target and the lag-1 features (whiskers at 1.5 x IQR)\n"
                   "Orange points lie outside the whiskers; they were inspected and kept")
    axis.grid(axis="y", visible=False)
    save_figure(figure, "fig_05_feature_boxplots")

    most_outliers = outliers.sort_values("outlier_pct", ascending=False).head(3)
    target_row = outliers[outliers["variable"] == TARGET_COLUMN].iloc[0]
    # Name the regions behind the feature with the most values outside the fences.
    top_feature = outliers[outliers["variable"] != TARGET_COLUMN].sort_values("outlier_pct", ascending=False).iloc[0]
    top_feature_regions = (panel_stage1.groupby(["geo", "region_name"])[top_feature["variable"]].mean()
                           .nlargest(3).reset_index())
    write_caption(
        "fig_05_feature_boxplots",
        "Outlier inspection with boxplots and the IQR rule",
        f"""Each variable is standardised so that all boxes share one axis; whiskers end at 1.5 times the
        interquartile range. The target has {int(target_row['n_above'])} region-years above the upper fence of
        {target_row['upper_fence']:.1f}% ({target_row['outlier_pct']:.1f}% of the sample) and
        {int(target_row['n_below'])} below the lower fence: very high youth unemployment is the phenomenon under
        study, not an error. The variables with the most values outside the fences are
        {join_names([f"{in_sentence(row.label)} ({row.outlier_pct:.1f}%)" for row in most_outliers.itertuples()])}.
        For {in_sentence(top_feature['label'])}, the highest regional averages are in
        {join_names([f"{row.region_name} ({row.geo}, {getattr(row, top_feature['variable']):.1f})" for row in top_feature_regions.itertuples()])}.
        No observation was removed. GDP per inhabitant, population
        and population density enter in logs, which pulls in their long right tails (counts per variable in
        tab_14).""",
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def key_facts(panel_stage1: pd.DataFrame, panel_stage2: pd.DataFrame, region_year: pd.DataFrame) -> dict:
    """Facts about the predictive problem that the report quotes; saved so they are computed once."""
    with_lag = panel_stage1.dropna(subset=[LAGGED_TARGET_COLUMN])
    year_on_year_change = with_lag[TARGET_COLUMN] - with_lag[LAGGED_TARGET_COLUMN]
    target = panel_stage1[TARGET_COLUMN]
    country_means = panel_stage1.groupby("country")[TARGET_COLUMN].transform("mean")
    region_means = panel_stage1.groupby("geo")[TARGET_COLUMN].transform("mean")
    flagged = panel_stage1["target_low_reliability"] == 1
    # NEET is excluded from the predictors because it overlaps with the target: show the overlap once.
    neet_overlap = region_year[["neet_rate_15_29", TARGET_COLUMN]].dropna()
    regional_ai = panel_stage2[panel_stage2[AI_GRANULARITY_COLUMN] == "NUTS2"]
    return {
        "persistence_correlation": float(with_lag[[TARGET_COLUMN, LAGGED_TARGET_COLUMN]].corr().iloc[0, 1]),
        "region_years_with_lagged_target": len(with_lag),
        "mean_yearly_change": float(year_on_year_change.mean()), "sd_yearly_change": float(year_on_year_change.std()),
        "no_change_rmse": float(np.sqrt((year_on_year_change ** 2).mean())),
        "variance_share_between_countries_pct": float(100 * country_means.var(ddof=0) / target.var(ddof=0)),
        "variance_share_between_regions_pct": float(100 * region_means.var(ddof=0) / target.var(ddof=0)),
        "very_high_rate_pct": VERY_HIGH_RATE_PCT,
        "share_above_very_high_rate_pct": float(100 * (target > VERY_HIGH_RATE_PCT).mean()),
        "low_reliability_share_pct": float(100 * flagged.mean()),
        "mean_target_flagged": float(target[flagged].mean()), "mean_target_unflagged": float(target[~flagged].mean()),
        "neet_correlation_with_target": float(neet_overlap.corr().iloc[0, 1]), "neet_region_years": len(neet_overlap),
        "regional_ai_region_years": len(regional_ai), "regional_ai_countries": int(regional_ai["country"].nunique()),
        "regional_ai_share_pct": float(100 * len(regional_ai) / len(panel_stage2)),
    }


def main() -> None:
    """Tables 11 to 16, figures 1 to 5 with their captions, and the key facts about the predictive problem."""
    panel_stage1 = pd.read_csv(require_file(PROCESSED_DATA_DIR / "panel_stage1.csv", "02_build_panel.py"))
    panel_stage2 = pd.read_csv(require_file(PROCESSED_DATA_DIR / "panel_stage2.csv", "02_build_panel.py"))
    region_year = pd.read_csv(require_file(PROCESSED_DATA_DIR / "region_year_indicators.csv", "02_build_panel.py"))
    data_dictionary = pd.read_csv(require_file(PROCESSED_DATA_DIR / "data_dictionary.csv", "02_build_panel.py"))
    lookup = pd.read_csv(require_file(PROCESSED_DATA_DIR / "nuts_lookup.csv", "02_build_panel.py"))
    # Data check straight after import: one row per region and year in every table.
    duplicate_keys = {name: int(table.duplicated(["geo", "year"]).sum()) for name, table in
                      (("panel_stage1", panel_stage1), ("panel_stage2", panel_stage2), ("region_year_indicators", region_year))}
    print("Duplicate region-year keys: " + ", ".join(f"{name} {count}" for name, count in duplicate_keys.items()))
    print(f"Stage 1 panel: {panel_stage1.shape[0]} region-years, {panel_stage1['geo'].nunique()} regions, "
          f"target years {panel_stage1['year'].min()}-{panel_stage1['year'].max()}")
    print(f"Stage 2 panel: {panel_stage2.shape[0]} region-years, {panel_stage2['geo'].nunique()} regions, "
          f"target years {panel_stage2['year'].min()}-{panel_stage2['year'].max()}")

    print_section("TABLE: SAMPLE COMPOSITION")
    by_country, by_year = sample_composition_tables(panel_stage1, lookup)
    print(by_country.round(1).to_string(index=False))
    print()
    print(by_year.round(1).to_string(index=False))
    save_table(by_country, "tab_11_sample_composition_by_country", float_format="%.1f")
    save_table(by_year, "tab_12_sample_composition_by_year", float_format="%.1f")

    print_section("TABLE: DESCRIPTIVE STATISTICS")
    statistics = descriptive_statistics(panel_stage1, panel_stage2, data_dictionary)
    with pd.option_context("display.width", 250, "display.max_colwidth", 48):
        print(statistics.drop(columns="variable").round(2).to_string(index=False))
    save_table(statistics, "tab_13_descriptive_statistics", float_format="%.2f")

    print_section("TABLE: OUTLIERS BY THE IQR RULE (inspected, none removed)")
    outliers = iqr_outlier_table(panel_stage1, panel_stage2)
    print(outliers.drop(columns="variable").round(2).to_string(index=False))
    save_table(outliers, "tab_14_iqr_outliers", float_format="%.2f")

    print_section("FIGURES")
    figure_target_distribution(panel_stage1, by_year)
    figure_target_map(region_year, lookup)
    correlation_with_target, high_pairs = figure_correlation_heatmap(panel_stage1)
    figure_ai_oja_scatter(panel_stage2)
    figure_feature_boxplots(panel_stage1, panel_stage2, outliers)

    print_section("TABLE: CORRELATION WITH THE TARGET")
    print(correlation_with_target.drop(columns="feature").round(3).to_string(index=False))
    save_table(correlation_with_target, "tab_15_correlation_with_target")
    print(f"\nFeature pairs with |r| >= {HIGH_CORRELATION_THRESHOLD}:")
    print(high_pairs.round(3).to_string(index=False))
    save_table(high_pairs, "tab_16_high_feature_correlations")

    # ---- Facts about the predictive problem (quoted in the report) --------------
    print_section("KEY FACTS ABOUT THE PREDICTIVE PROBLEM")
    facts = key_facts(panel_stage1, panel_stage2, region_year)
    print(f"  Persistence: corr(target t, target t-1) = {facts['persistence_correlation']:.3f} on "
          f"{facts['region_years_with_lagged_target']} region-years; year-on-year change has mean "
          f"{facts['mean_yearly_change']:+.2f} points, sd {facts['sd_yearly_change']:.2f}, RMSE of 'no change' = "
          f"{facts['no_change_rmse']:.2f} points")
    print(f"  Variance of the target explained by country means: {facts['variance_share_between_countries_pct']:.1f}%; "
          f"by region means: {facts['variance_share_between_regions_pct']:.1f}% (the rest is change within regions over time)")
    print(f"  Low-reliability (u) target values: {facts['low_reliability_share_pct']:.1f}% of stage 1 region-years; "
          f"mean target of flagged rows {facts['mean_target_flagged']:.1f}% vs {facts['mean_target_unflagged']:.1f}% "
          "for unflagged rows")
    print(f"  NEET rate 15-29 vs target, same year: r = {facts['neet_correlation_with_target']:.3f} on "
          f"{facts['neet_region_years']} region-years (descriptive only; NEET is never a predictor)")
    print(f"  AI adoption at genuinely regional level: {facts['regional_ai_region_years']} of {len(panel_stage2)} stage 2 "
          f"region-years ({facts['regional_ai_share_pct']:.1f}%), in {facts['regional_ai_countries']} countries")
    summary = {"duplicate_region_year_keys": duplicate_keys, **facts}
    write_summary("descriptives_summary", summary)
    print("\n  saved outputs/summaries/descriptives_summary.json; captions written to outputs/figures/captions.md")


if __name__ == "__main__":
    main()
