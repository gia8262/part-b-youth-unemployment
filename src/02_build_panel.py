"""Step 2: build the modelling panels (NUTS 2 region x year) from the cached Eurostat pulls.

Reads
    data/raw/<dataset_code>.csv                 written by 01_download_eurostat.py
    GISCO NUTS 2024 level-2 boundaries          downloaded once to data/raw/ (674 KB)

Writes (data/processed/)
    nuts_lookup.csv                  the 244 EU27 NUTS 2 regions (code, name, country, level, ...)
    region_year_indicators.csv       every indicator in its own year, before lagging and
                                     imputation. For descriptives and maps only: it holds NEET
                                     and same-year values, so it is NOT a modelling table.
    panel_stage1.csv                 target years 2016-2025, lag-1 features (structural panel)
    panel_stage2.csv                 target years 2024-2025, Stage 1 features + AI + job ads
    panel_stage2_forecast_2026.csv   2025 feature values per region, to predict 2026
    imputation_log.csv               one line per imputed or derived cell (region, year, method)
    data_dictionary.csv              auto-generated description of every panel column

Writes (outputs/tables/, CSV and Markdown)
    tab_03_nuts_code_changes         regions affected by NUTS version changes
    tab_04_geo_code_check_by_dataset obsolete / absent NUTS 2 codes per dataset
    tab_05_missing_rule_30pct        missing share per feature and the keep/drop decision
    tab_06_missing_by_country        missing share (%) per country x feature, before imputation
    tab_07_granularity_shares        share of region-years per territorial level, per feature
    tab_08_imputation_summary        imputed cells per feature and method
    tab_09_panel_row_counts          rows left after each preparation step
    tab_10_target_flags              Eurostat flags on the target values

Preparation rules, in the order they are applied (comments in the code refer to these numbers):
    1  long format first: each pull is melted to geo, year, value, flag
    2  keep the EU27 NUTS 2 regions of NUTS 2024; aggregates and extra-regio codes drop out
    3  NUTS harmonisation: old codes of unchanged regions are relabelled; regions that were
       split inherit the old region's FEATURE values for earlier years (never the target)
    4  granularity fill: where a country publishes an indicator only at NUTS 1 or national
       level, each NUTS 2 child takes the parent value and the level is recorded
    5  Eurostat flags are kept and counted (u = low reliability, b = break in series)
    6  missing values: (a) drop region-years without a target, (b) flag features missing
       for more than 30% of region-years, (c) impute the rest and log every imputed cell
    7  log-transform GDP per inhabitant, population density and total population
    8  lags: every feature enters as its value in t-1
    9  leakage: NEET, same-year unemployment and the unemployment ratio never enter the panels
   10  data dictionary: every panel column is described automatically

Run from the repository root:  python src/02_build_panel.py
"""

from __future__ import annotations

from datetime import datetime

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from utils import (
    COVID_TARGET_YEARS,
    EU27_COUNTRY_NAMES,
    FIRST_FEATURE_YEAR,
    FIRST_PULL_YEAR,
    FORECAST_TARGET_YEAR,
    NUTS_PREDECESSORS,
    NUTS_RECODES,
    NUTS_UNKNOWN_REGION_CODES,
    PROCESSED_DATA_DIR,
    PULL_LOG_PATH,
    RAW_DATA_DIR,
    STAGE1_TARGET_YEARS,
    STAGE2_TARGET_YEARS,
    apply_nuts_recodes,
    has_flag,
    is_eu27_nuts2,
    print_section,
    read_raw_dataset_long,
    save_table,
)

GISCO_NUTS2_URL = (
    "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/"
    "NUTS_RG_20M_2024_4326_LEVL_2.geojson"
)
GISCO_NUTS2_PATH = RAW_DATA_DIR / "NUTS_RG_20M_2024_4326_LEVL_2.geojson"

PANEL_YEARS = list(range(FIRST_PULL_YEAR, 2026))   # indicator years kept: 2014 ... 2025
MISSING_SHARE_LIMIT_PCT = 30.0                     # rule 6(b)
MAX_CARRY_FORWARD_YEARS = 2                        # end-of-series rule (decision of 22 Nov 2026)
STAGE2_FIRST_FEATURE_YEAR = 2023                   # first year of the regional AI table

# --------------------------------------------------------------------------- #
# Indicator registry: every variable built from the raw pulls.
#   role   target | robustness_target | feature | feature_stage2 | descriptive_only
#   fill   none        only relabel unchanged regions (targets and descriptive variables)
#          structural  rules 3 + 4: predecessor region, then NUTS 1 / national parent for
#                      years in which the country publishes nothing at NUTS 2
#          every_year  the rule for AI adoption: regional value where available,
#                      otherwise NUTS 1, otherwise national, in every year
#   Sources: 'select' picks one series; 'ratio' divides the sum of several series by a
#   denominator (x100); 'quarterly_mean' averages four quarters; 'builder' names a function.
# --------------------------------------------------------------------------- #
INDICATORS = [
    # ---- target and other unemployment series --------------------------------
    dict(name="youth_unemp_rate_15_29", role="target", group="target", dataset="lfst_r_lfu3rt",
         select={"age": "Y15-29"}, fill="none",
         definition="Youth unemployment rate: unemployed aged 15-29 as % of the labour force aged 15-29 (EU-LFS)",
         unit="% of labour force 15-29"),
    dict(name="youth_unemp_rate_15_24", role="robustness_target", group="target", dataset="lfst_r_lfu3rt",
         select={"age": "Y15-24"}, fill="none",
         definition="Youth unemployment rate, age 15-24 (robustness check only)",
         unit="% of labour force 15-24"),
    dict(name="unemp_rate_15_74", role="feature", group="economic", dataset="lfst_r_lfu3rt",
         select={"age": "Y15-74"}, fill="structural",
         definition="Total unemployment rate, age 15-74 (enters lagged only)",
         unit="% of labour force 15-74"),
    # ---- digital adoption, households and individuals (ICT survey) ------------
    dict(name="hh_internet_access", role="feature", group="digital", dataset="isoc_r_iacc_h",
         select={}, fill="structural",
         definition="Households with internet access at home", unit="% of households"),
    dict(name="hh_broadband", role="feature", group="digital", dataset="isoc_r_broad_h",
         select={}, fill="structural",
         definition="Households with broadband access (table discontinued after 2021)", unit="% of households"),
    dict(name="internet_daily_use", role="feature", group="digital", dataset="isoc_r_iuse_i",
         select={"indic_is": "I_IDAY"}, fill="structural",
         definition="Individuals using the internet daily", unit="% of individuals 16-74"),
    dict(name="internet_use_last_3m", role="feature", group="digital", dataset="isoc_r_iuse_i",
         select={"indic_is": "I_IU3"}, fill="structural",
         definition="Individuals who used the internet in the last 3 months", unit="% of individuals 16-74"),
    dict(name="internet_banking", role="feature", group="digital", dataset="isoc_r_iuse_i",
         select={"indic_is": "I_IUBK"}, fill="structural",
         definition="Individuals using internet banking", unit="% of individuals 16-74"),
    dict(name="social_network_use", role="feature", group="digital", dataset="isoc_r_iuse_i",
         select={"indic_is": "I_IUSNET"}, fill="structural",
         definition="Individuals participating in social networks", unit="% of individuals 16-74"),
    dict(name="online_purchase_12m", role="feature", group="digital", dataset="isoc_r_blt12_i",
         select={}, fill="structural",
         definition="Individuals who ordered goods or services online in the last 12 months",
         unit="% of individuals 16-74"),
    dict(name="egov_interaction_old_definition", role="feature", group="digital", dataset="isoc_r_gov_i",
         select={"indic_is": "I_IUGOV12"}, fill="structural",
         definition="Individuals interacting online with public authorities, definition used until 2021",
         unit="% of individuals 16-74"),
    dict(name="egov_interaction_new_definition", role="feature", group="digital", dataset="isoc_r_gov_i",
         select={"indic_is": "I_IUGOV1"}, fill="structural",
         definition="Individuals interacting online with public authorities, definition used from 2022",
         unit="% of individuals 16-74"),
    # ---- economic ------------------------------------------------------------
    dict(name="gdp_pps_per_inhabitant", role="feature", group="economic", dataset="nama_10r_2gdp",
         select={}, fill="structural", log=True,
         definition="Gross domestic product per inhabitant in purchasing power standards (EU27 from 2020)",
         unit="PPS per inhabitant"),
    dict(name="hh_disposable_income_pps", role="feature", group="economic", dataset="nama_10r_2hhinc",
         select={}, fill="structural", log=True,
         definition="Net disposable income of households per inhabitant (optional feature)",
         unit="PPS per inhabitant"),
    dict(name="employment_rate_20_64", role="feature", group="economic", dataset="lfst_r_lfe2emprt",
         select={}, fill="structural",
         definition="Employment rate, age 20-64", unit="% of population 20-64"),
    dict(name="emp_share_info_comm", role="feature", group="economic", dataset="lfst_r_lfe2en2",
         ratio=([{"nace_r2": "J"}], {"nace_r2": "TOTAL"}), fill="structural",
         definition="Employment in NACE section J (information and communication) as a share of total employment, age 15-64",
         unit="% of employment"),
    dict(name="emp_share_industry", role="feature", group="economic", dataset="lfst_r_lfe2en2",
         ratio=([{"nace_r2": "B-E"}], {"nace_r2": "TOTAL"}), fill="structural",
         definition="Employment in industry except construction (NACE B-E) as a share of total employment, age 15-64",
         unit="% of employment"),
    dict(name="emp_share_high_tech", role="feature", group="economic", dataset="htec_emp_reg2",
         select={"nace_r2": "HTC"}, fill="structural",
         definition="Employment in high-technology sectors (high-tech manufacturing and knowledge-intensive high-tech services)",
         unit="% of employment"),
    dict(name="emp_share_knowledge_services", role="feature", group="economic", dataset="htec_emp_reg2",
         select={"nace_r2": "KIS"}, fill="structural",
         definition="Employment in knowledge-intensive services", unit="% of employment"),
    dict(name="rd_expenditure_pct_gdp", role="feature", group="economic", dataset="rd_e_gerdreg",
         select={}, fill="structural",
         definition="Gross domestic expenditure on R&D, all sectors", unit="% of GDP"),
    # ---- demography ----------------------------------------------------------
    dict(name="youth_population_share", role="feature", group="demographic", dataset="demo_r_pjangrp3",
         ratio=([{"age": "Y15-19"}, {"age": "Y20-24"}, {"age": "Y25-29"}], {"age": "TOTAL"}), fill="structural",
         definition="Population aged 15-29 as a share of total population on 1 January", unit="% of population"),
    dict(name="population_total", role="feature", group="demographic", dataset="demo_r_pjangrp3",
         select={"age": "TOTAL"}, fill="structural", log=True,
         definition="Total population on 1 January", unit="persons"),
    dict(name="population_density", role="feature", group="demographic", dataset="demo_r_d3dens",
         select={}, fill="structural", log=True, allow_predecessor=False,
         definition="Population density (NUTS 2 rows of the table; derived as population / area where not published)",
         unit="persons per km2"),
    # ---- education -----------------------------------------------------------
    dict(name="tertiary_attainment_25_64", role="feature", group="education", dataset="edat_lfse_04",
         select={"age": "Y25-64"}, fill="structural",
         definition="Population aged 25-64 with tertiary education (ISCED 5-8)", unit="% of population 25-64"),
    dict(name="tertiary_attainment_25_34", role="feature", group="education", dataset="edat_lfse_04",
         select={"age": "Y25-34"}, fill="structural",
         definition="Population aged 25-34 with tertiary education (ISCED 5-8)", unit="% of population 25-34"),
    dict(name="early_leavers_18_24", role="feature", group="education", dataset="edat_lfse_16",
         select={}, fill="structural",
         definition="Early leavers from education and training, age 18-24", unit="% of population 18-24"),
    dict(name="adult_learning_25_64", role="feature", group="education", dataset="trng_lfse_04",
         select={}, fill="structural",
         definition="Participation in education and training in the last 4 weeks, age 25-64",
         unit="% of population 25-64"),
    dict(name="neet_rate_15_29", role="descriptive_only", group="education", dataset="edat_lfse_22",
         select={}, fill="none",
         definition="Young people neither in employment nor in education and training, age 15-29. "
                    "Descriptive use only: it overlaps with the target and is never a predictor",
         unit="% of population 15-29"),
    # ---- AI adoption and digital labour demand (Stage 2 only) -----------------
    dict(name="ai_ent_share", role="feature_stage2", group="ai_labour_demand",
         dataset="isoc_r_eb_ain2 + isoc_eb_ai", builder="ai", fill="every_year",
         definition="Enterprises with 10+ employees using at least one AI technology (regional table; "
                    "national value from isoc_eb_ai where no regional value is published)",
         unit="% of enterprises"),
    dict(name="oja_ict_specialist_share", role="feature_stage2", group="ai_labour_demand",
         dataset="isoc_sk_oja1", quarterly_mean=True, fill="structural",
         definition="Online job advertisements for ICT specialists as a share of all online job ads, "
                    "mean of the four quarters (experimental statistics)",
         unit="% of online job ads"),
]

# Decisions on features, taken on 22 November 2026. Rule 6(b) only reports the features
# that fail the 30% rule; nothing is dropped without a decision recorded here, and the
# script stops if a feature fails the rule and has no entry.
FEATURE_DECISIONS = {
    "hh_broadband": (
        "drop", "fails the 30% rule; Eurostat discontinued the table after 2021, so there is "
                "no value for feature years 2022-2024 (decision of 22 Nov 2026)"),
    "egov_interaction_old_definition": (
        "drop", "fails the 30% rule; definition ends in 2021 and is not comparable with the "
                "new one (decision of 22 Nov 2026)"),
    "egov_interaction_new_definition": (
        "drop", "fails the 30% rule; definition starts in 2022 (decision of 22 Nov 2026)"),
    "hh_disposable_income_pps": (
        "drop", "optional feature; not yet published for 2024 in 15 countries and correlated "
                "0.87 with GDP per inhabitant (decision of 22 Nov 2026)"),
}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def final_feature_name(indicator: dict) -> str:
    """Name of the feature after transformation (log_ prefix for log-transformed ones)."""
    return f"log_{indicator['name']}" if indicator.get("log") else indicator["name"]


def matrix_to_long(matrix: pd.DataFrame, value_name: str) -> pd.DataFrame:
    """Region x year matrix -> long table with columns geo, year, <value_name>."""
    long_table = matrix.rename_axis(index="geo").reset_index().melt(
        id_vars="geo", var_name="year", value_name=value_name
    )
    long_table["year"] = long_table["year"].astype(int)
    return long_table


def merge_and_report(left: pd.DataFrame, right: pd.DataFrame, label: str) -> pd.DataFrame:
    """Left-merge on (geo, year), then print row counts and missing values of the new columns."""
    merged = left.merge(right, on=["geo", "year"], how="left", validate="1:1")
    new_columns = [col for col in right.columns if col not in ("geo", "year")]
    missing_cells = merged[new_columns].isna().sum()
    columns_with_gaps = missing_cells[missing_cells > 0]
    print(f"  merge [{label}]: {len(left)} rows before, {len(merged)} after; "
          f"{len(new_columns)} new columns, {len(columns_with_gaps)} of them with missing values")
    if len(columns_with_gaps):
        print("     missing cells: " + ", ".join(f"{col}={count}" for col, count in columns_with_gaps.items()))
    return merged


# --------------------------------------------------------------------------- #
# NUTS lookup (rule 3)
# --------------------------------------------------------------------------- #
def load_nuts_lookup() -> pd.DataFrame:
    """Download (once) the GISCO NUTS 2024 level-2 boundaries and build the region lookup."""
    if not GISCO_NUTS2_PATH.exists():
        print(f"  downloading {GISCO_NUTS2_URL}")
        response = requests.get(GISCO_NUTS2_URL, timeout=120)
        response.raise_for_status()   # hard rule: stop if the download fails
        GISCO_NUTS2_PATH.write_bytes(response.content)
        pd.DataFrame([{
            "code": "GISCO_NUTS_RG_20M_2024_LEVL_2", "pull_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "rows": "", "observations": "", "years_covered": "NUTS 2024", "geo_codes_count": "",
            "eurostat_last_update": "", "filters": "level 2 boundaries, 1:20 million, EPSG 4326",
        }]).to_csv(PULL_LOG_PATH, mode="a", index=False, header=not PULL_LOG_PATH.exists())
    else:
        print(f"  cached: {GISCO_NUTS2_PATH.name}")

    boundaries = gpd.read_file(GISCO_NUTS2_PATH)
    # Area from the boundary polygons in an equal-area projection (ETRS89-LAEA). Used only
    # as a fallback when Eurostat publishes no density for a region (see derive_density).
    boundaries["area_km2_gisco"] = boundaries.to_crs(epsg=3035).geometry.area / 1e6
    lookup = boundaries.loc[boundaries["NUTS_ID"].map(is_eu27_nuts2)].copy()
    lookup = pd.DataFrame({
        "code": lookup["NUTS_ID"],
        "name": lookup["NAME_LATN"].str.strip(),   # a few GISCO names carry a trailing space
        "country": lookup["CNTR_CODE"],
        "country_name": lookup["CNTR_CODE"].map(EU27_COUNTRY_NAMES),
        "level": lookup["LEVL_CODE"].astype(int),
        "nuts1_code": lookup["NUTS_ID"].str[:3],
        "area_km2_gisco": lookup["area_km2_gisco"].round(1),
    }).sort_values("code").reset_index(drop=True)

    # Document which regions are affected by code changes between NUTS versions.
    recoded_from = {new: old for old, new in NUTS_RECODES.items()}
    lookup["code_change"] = "none"
    lookup.loc[lookup["code"].isin(recoded_from), "code_change"] = "recoded (same region)"
    lookup.loc[lookup["code"].isin(NUTS_PREDECESSORS), "code_change"] = "split or reshaped"
    lookup["earlier_code"] = lookup["code"].map({**recoded_from, **NUTS_PREDECESSORS}).fillna("")
    return lookup


# --------------------------------------------------------------------------- #
# Rule 1: long format sources per indicator (all territorial levels)
# --------------------------------------------------------------------------- #
def select_series(dataset_long: pd.DataFrame, selection: dict) -> pd.DataFrame:
    """Rows of a long dataset that match every dimension=code pair in 'selection'."""
    keep = pd.Series(True, index=dataset_long.index)
    for dimension, code in selection.items():
        keep &= dataset_long[dimension] == code
    return dataset_long.loc[keep, ["geo", "year", "value", "flag"]]


def build_ai_source(datasets: dict) -> pd.DataFrame:
    """AI adoption: NUTS 2 / NUTS 1 rows from the regional table, national rows from isoc_eb_ai."""
    regional_table = datasets["isoc_r_eb_ain2"][["geo", "year", "value", "flag", "geo_level"]]
    national_table = datasets["isoc_eb_ai"][["geo", "year", "value", "flag", "geo_level"]]
    # isoc_eb_ai also has a 2021 wave, two years before the regional table starts. It is
    # left out so that no 2022 value is interpolated between a national and a regional figure.
    national_table = national_table[national_table["year"] >= STAGE2_FIRST_FEATURE_YEAR]
    regional_rows = regional_table[regional_table["geo_level"].isin(["NUTS2", "NUTS1"])]
    national_rows = national_table[national_table["geo_level"] == "national"]

    # The regional table repeats the national figures; check that both tables agree.
    comparison = national_rows.merge(
        regional_table[regional_table["geo_level"] == "national"], on=["geo", "year"], suffixes=("_national", "_regional")
    ).dropna(subset=["value_national", "value_regional"])
    largest_gap = (comparison["value_national"] - comparison["value_regional"]).abs().max()
    print(f"  AI: national values in isoc_eb_ai and isoc_r_eb_ain2 compared on {len(comparison)} "
          f"country-years, largest absolute difference = {largest_gap:.2f} points")
    return pd.concat([regional_rows, national_rows])[["geo", "year", "value", "flag"]]


def build_indicator_source(indicator: dict, datasets: dict) -> pd.DataFrame:
    """Long table (geo, year, value, flag) for one indicator at every published level."""
    if indicator.get("builder") == "ai":
        source = build_ai_source(datasets)
    elif indicator.get("quarterly_mean"):
        # Annual value = mean of the four quarters; years with fewer than four quarters
        # (2019 has only Q4, 2026 is incomplete) are not used.
        quarterly = datasets[indicator["dataset"]].dropna(subset=["value"])
        yearly = quarterly.groupby(["geo", "year"])["value"].agg(["mean", "count"]).reset_index()
        source = yearly.loc[yearly["count"] == 4, ["geo", "year", "mean"]].rename(columns={"mean": "value"})
        source["flag"] = ""
    elif "ratio" in indicator:
        numerator_selections, denominator_selection = indicator["ratio"]
        dataset_long = datasets[indicator["dataset"]]
        numerator_parts = [
            select_series(dataset_long, selection).set_index(["geo", "year"]) for selection in numerator_selections
        ]
        # min_count=len(parts): the sum is missing if any component is missing.
        numerator = pd.concat([part["value"] for part in numerator_parts], axis=1).sum(
            axis=1, min_count=len(numerator_parts)
        )
        denominator = select_series(dataset_long, denominator_selection).set_index(["geo", "year"])["value"]
        source = (100 * numerator / denominator).rename("value").reset_index()
        numerator_flag = numerator_parts[0]["flag"].rename("flag").reset_index()
        source = source.merge(numerator_flag, on=["geo", "year"], how="left")
    else:
        source = select_series(datasets[indicator["dataset"]], indicator["select"]).copy()

    source = source[~source["geo"].isin(NUTS_UNKNOWN_REGION_CODES)]
    source["flag"] = source["flag"].fillna("")
    return apply_nuts_recodes(source)


# --------------------------------------------------------------------------- #
# Rules 2, 3 and 4: region x year matrices, predecessor fill, granularity fill
# --------------------------------------------------------------------------- #
def harmonise_indicator(indicator: dict, source: pd.DataFrame, lookup: pd.DataFrame) -> dict:
    """Build the region x year matrices of one indicator on the NUTS 2024 region list.

    Returns a dict with
        values   float matrix, 244 regions x PANEL_YEARS
        flags    Eurostat flag of each published NUTS 2 value ('' otherwise)
        origin   where each value comes from: 'NUTS2', 'predecessor', 'NUTS1', 'national', or ''
    """
    regions = lookup["code"].tolist()
    all_values = source.pivot(index="geo", columns="year", values="value").reindex(columns=PANEL_YEARS)
    all_flags = source.pivot(index="geo", columns="year", values="flag").reindex(columns=PANEL_YEARS)

    values = all_values.reindex(regions)
    flags = all_flags.reindex(regions).fillna("").astype(object)
    origin = pd.DataFrame(np.where(values.notna(), "NUTS2", ""), index=regions, columns=PANEL_YEARS).astype(object)

    if indicator["fill"] == "none":
        return {"values": values, "flags": flags, "origin": origin}

    # Rule 3: a split region inherits the feature value of the old region it came from.
    if indicator.get("allow_predecessor", True):
        for new_code, old_code in NUTS_PREDECESSORS.items():
            if old_code not in all_values.index:
                continue
            old_region_values = all_values.loc[old_code]
            take_from_old = values.loc[new_code].isna() & old_region_values.notna()
            values.loc[new_code, take_from_old] = old_region_values[take_from_old]
            origin.loc[new_code, take_from_old] = "predecessor"

    # Rule 4: granularity fill from the NUTS 1 or national parent.
    # A parent with exactly one NUTS 2 child covers the same territory as the child
    # (Cyprus, Estonia, Latvia, Luxembourg, Malta; Berlin, Madrid, ...), so its value
    # is the region's own value and is recorded as 'NUTS2'.
    children_per_nuts1 = lookup["nuts1_code"].value_counts()
    children_per_country = lookup["country"].value_counts()

    def parent_value(region: str, year: int):
        for level, parent_code, children in (
            ("NUTS1", region[:3], children_per_nuts1[region[:3]]),
            ("national", region[:2], children_per_country[region[:2]]),
        ):
            if parent_code in all_values.index and pd.notna(all_values.at[parent_code, year]):
                return all_values.at[parent_code, year], ("NUTS2" if children == 1 else level)
        return np.nan, ""

    for country, country_regions in lookup.groupby("country")["code"]:
        country_regions = country_regions.tolist()
        has_regional_value = values.loc[country_regions].notna().any(axis=0)   # per year
        regional_years = [year for year in PANEL_YEARS if has_regional_value[year]]
        for year in PANEL_YEARS:
            if indicator["fill"] == "structural":
                # Fill only years in which the country publishes nothing at NUTS 2 and which
                # lie before its first regional year (or the country never reports regionally).
                # A gap year between two regional years is interpolated later (rule 6c);
                # a gap after the last regional year is carried forward (end-of-series rule).
                if has_regional_value[year] or (regional_years and year > regional_years[0]):
                    continue
            for region in country_regions:
                if pd.isna(values.at[region, year]):
                    filled_value, level = parent_value(region, year)
                    if pd.notna(filled_value):
                        values.at[region, year] = filled_value
                        origin.at[region, year] = level
    return {"values": values, "flags": flags, "origin": origin}


def derive_density(harmonised: dict, lookup: pd.DataFrame) -> pd.DataFrame:
    """Fill unpublished population density with population / area and return the derived cells.

    demo_r_d3dens has no NUTS 2 rows for some region-years (two Croatian regions, the new
    Portuguese regions before 2023, every region in 2025). Density is by definition
    population / area, so it is computed instead of imputed: the area of a region is the
    median of population / published density over the years where both exist; for a region
    with no published density at all, the area of its GISCO boundary polygon is used.
    """
    density = harmonised["population_density"]["values"]
    population = harmonised["population_total"]["values"]
    implied_area = (population / density).median(axis=1)
    polygon_area = lookup.set_index("code")["area_km2_gisco"]

    # How close is the polygon area to the area implied by Eurostat's own density?
    relative_gap = ((polygon_area - implied_area) / implied_area).abs().dropna()
    regions_without_density = implied_area.index[implied_area.isna()].tolist()
    print(f"  density: area implied by Eurostat density available for {implied_area.notna().sum()} regions; "
          f"GISCO polygon area differs from it by a median of {100 * relative_gap.median():.1f}%")
    print(f"  density: polygon area used for {len(regions_without_density)} regions with no published "
          f"density: {regions_without_density}")

    area = implied_area.fillna(polygon_area)
    derived_density = population.div(area, axis=0)
    is_derived = density.isna() & derived_density.notna()
    harmonised["population_density"]["values"] = density.fillna(derived_density)
    harmonised["population_density"]["origin"] = harmonised["population_density"]["origin"].mask(is_derived, "NUTS2")

    derived_cells = matrix_to_long(is_derived, "is_derived")
    derived_cells = derived_cells[derived_cells["is_derived"]].drop(columns="is_derived")
    derived_cells["indicator"] = "population_density"
    derived_cells["method"] = "derived_population_over_area"
    print(f"  density: {len(derived_cells)} region-years derived as population / area "
          f"({(derived_cells['year'] == 2025).sum()} of them for 2025, which Eurostat has not published yet)")
    return derived_cells


# --------------------------------------------------------------------------- #
# Rule 6(c): imputation
# --------------------------------------------------------------------------- #
def impute_feature_matrix(values: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute one feature matrix (regions x years) and return (imputed values, method per cell).

    Order of the three steps:
      1. linear interpolation within the region between neighbouring observed years
         (interior gaps only, never extrapolation);
      2. median of the values observed in the same country and year;
      3. end-of-series rule: carry the last value forward, at most MAX_CARRY_FORWARD_YEARS
         years (for years that are not published yet anywhere in the country).
    """
    country_of_region = pd.Series([code[:2] for code in values.index], index=values.index)
    method = pd.DataFrame("", index=values.index, columns=values.columns).astype(object)

    interpolated = values.interpolate(method="linear", axis=1, limit_area="inside")
    method = method.mask(values.isna() & interpolated.notna(), "interpolated")

    country_year_median = values.groupby(country_of_region).transform("median")
    with_median = interpolated.fillna(country_year_median)
    method = method.mask(interpolated.isna() & with_median.notna(), "country_year_median")

    carried_forward = with_median.ffill(axis=1, limit=MAX_CARRY_FORWARD_YEARS)
    method = method.mask(with_median.isna() & carried_forward.notna(), "carried_forward")
    return carried_forward, method


# --------------------------------------------------------------------------- #
# Reporting helpers
# --------------------------------------------------------------------------- #
def report_geo_codes(datasets: dict, lookup: pd.DataFrame) -> None:
    """Rule 3: compare the NUTS 2 codes of every dataset with the NUTS 2024 list."""
    regions = set(lookup["code"])
    check_rows = []
    old_code_usage = {}   # old code -> list of 'dataset (first-last year)'
    for code, dataset_long in datasets.items():
        observed = dataset_long.dropna(subset=["value"])
        observed = observed[(observed["year"] >= FIRST_FEATURE_YEAR) & observed["geo"].map(is_eu27_nuts2)]
        if observed.empty:
            continue   # national-only table (isoc_eb_ai)
        codes_present = set(observed["geo"])
        obsolete_codes = sorted(codes_present - regions)
        for old_code in obsolete_codes:
            years = observed.loc[observed["geo"] == old_code, "year"]
            old_code_usage.setdefault(old_code, []).append(f"{code} ({years.min()}-{years.max()})")
        check_rows.append({
            "dataset": code,
            "nuts2_codes_present": len(codes_present),
            "nuts2024_codes_present": len(codes_present & regions),
            "nuts2024_codes_absent": len(regions - codes_present),
            "codes_not_in_nuts2024": ", ".join(obsolete_codes) if obsolete_codes else "none",
        })
    geo_check = pd.DataFrame(check_rows)
    print(geo_check.to_string(index=False))
    save_table(geo_check, "tab_04_geo_code_check_by_dataset")

    change_rows = []
    name_of = lookup.set_index("code")["name"]
    for old_code, new_code in NUTS_RECODES.items():
        change_rows.append({"nuts2024_code": new_code, "region": name_of[new_code], "earlier_code": old_code,
                            "treatment": "recode: same region, all variables relabelled"})
    for new_code, old_code in NUTS_PREDECESSORS.items():
        change_rows.append({"nuts2024_code": new_code, "region": name_of[new_code], "earlier_code": old_code,
                            "treatment": "split/reshaped: features inherit the old region's value before "
                                         "the new series starts; target never inherited"})
    code_changes = pd.DataFrame(change_rows)
    code_changes["earlier_code_found_in"] = code_changes["earlier_code"].map(
        lambda old_code: "; ".join(old_code_usage.get(old_code, [])) or "not present in the pulls"
    )
    save_table(code_changes, "tab_03_nuts_code_changes")

    unmapped_codes = sorted(set(old_code_usage) - set(NUTS_RECODES) - set(NUTS_PREDECESSORS.values())
                            - NUTS_UNKNOWN_REGION_CODES)
    if unmapped_codes:
        raise SystemExit(f"NUTS 2 codes that are neither in NUTS 2024 nor in the mapping: {unmapped_codes}. "
                         f"Add them to NUTS_RECODES or NUTS_PREDECESSORS in utils.py.")
    regions_2021_to_2024 = [c for c in code_changes["nuts2024_code"] if c[:2] in ("NL", "PT")]
    print(f"\n  Regions affected by NUTS code changes: {len(code_changes)} of {len(lookup)} "
          f"({len(NUTS_RECODES)} relabelled, {len(NUTS_PREDECESSORS)} split or reshaped). "
          f"{len(regions_2021_to_2024)} of them stem from the NUTS 2021 -> 2024 revision "
          f"(Netherlands 2, Portugal 5); the others are older codes still present in some tables.")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    row_counts = []   # (panel, step, rows)

    # ---- NUTS lookup -------------------------------------------------------
    print_section("NUTS LOOKUP (GISCO NUTS 2024, level 2)")
    lookup = load_nuts_lookup()
    regions = lookup["code"].tolist()
    lookup.to_csv(PROCESSED_DATA_DIR / "nuts_lookup.csv", index=False)
    print(f"  {len(lookup)} EU27 NUTS 2 regions in {lookup['country'].nunique()} countries "
          f"-> data/processed/nuts_lookup.csv")

    # ---- Rule 1: long format -------------------------------------------------
    print_section("RULE 1: RAW PULLS IN LONG FORMAT")
    dataset_codes = sorted({
        code for indicator in INDICATORS for code in indicator["dataset"].split(" + ")
    })
    datasets = {}
    for code in dataset_codes:
        dataset_long = read_raw_dataset_long(code)
        dataset_long["year"] = dataset_long["period"].str[:4].astype(int)
        datasets[code] = dataset_long
        print(f"  {code:18s} {len(dataset_long):6d} long rows, {dataset_long['value'].notna().sum():6d} with a value, "
              f"{dataset_long['geo'].nunique():4d} geo codes")

    # ---- Rule 3: compare geo codes across datasets ----------------------------
    print_section("RULE 3: NUTS 2 CODES PER DATASET VS NUTS 2024")
    report_geo_codes(datasets, lookup)

    # ---- Rules 2-4: harmonised region x year matrices -------------------------
    print_section("RULES 2-4: REGION x YEAR MATRICES, PREDECESSOR AND GRANULARITY FILL")
    harmonised = {}
    for indicator in INDICATORS:
        source = build_indicator_source(indicator, datasets)
        harmonised[indicator["name"]] = harmonise_indicator(indicator, source, lookup)
    derived_density_cells = derive_density(harmonised, lookup)

    feature_years = [year for year in PANEL_YEARS if year >= FIRST_FEATURE_YEAR]
    coverage_rows = []
    for indicator in INDICATORS:
        origin = harmonised[indicator["name"]]["origin"][feature_years]
        level_counts = pd.Series(origin.to_numpy().ravel()).value_counts()
        coverage_rows.append({
            "indicator": indicator["name"], "fill_rule": indicator["fill"],
            "cells": origin.size,
            "NUTS2": level_counts.get("NUTS2", 0), "predecessor": level_counts.get("predecessor", 0),
            "NUTS1": level_counts.get("NUTS1", 0), "national": level_counts.get("national", 0),
            "missing": level_counts.get("", 0),
        })
    coverage = pd.DataFrame(coverage_rows)
    print(f"\n  Region-year cells per indicator, {feature_years[0]}-{feature_years[-1]} "
          f"({len(regions)} regions x {len(feature_years)} years = {len(regions) * len(feature_years)} cells):")
    print(coverage.to_string(index=False))

    # ---- Same-year indicator table (descriptives only) -------------------------
    region_year = matrix_to_long(harmonised["youth_unemp_rate_15_29"]["values"], "youth_unemp_rate_15_29")
    region_year = region_year.merge(
        matrix_to_long(harmonised["youth_unemp_rate_15_29"]["flags"], "youth_unemp_rate_15_29_flag"), on=["geo", "year"]
    )
    for indicator in INDICATORS[1:]:
        region_year = region_year.merge(
            matrix_to_long(harmonised[indicator["name"]]["values"], indicator["name"]), on=["geo", "year"]
        )
    region_year = region_year.merge(
        matrix_to_long(harmonised["ai_ent_share"]["origin"], "ai_granularity"), on=["geo", "year"]
    )
    region_year = lookup[["code", "name", "country"]].rename(columns={"code": "geo", "name": "region_name"}).merge(
        region_year, on="geo"
    ).sort_values(["geo", "year"])
    region_year.to_csv(PROCESSED_DATA_DIR / "region_year_indicators.csv", index=False)
    print(f"\n  saved data/processed/region_year_indicators.csv ({len(region_year)} rows; descriptive use only)")

    # ---- Rule 6(a): region-years with a target ---------------------------------
    print_section("RULE 8(a): REGION-YEARS WITH A PUBLISHED TARGET")
    target = harmonised["youth_unemp_rate_15_29"]
    target_long = matrix_to_long(target["values"], "youth_unemp_rate_15_29").merge(
        matrix_to_long(target["flags"], "target_flag"), on=["geo", "year"]
    )

    def start_panel(target_years: list[int], panel_label: str) -> pd.DataFrame:
        grid = target_long[target_long["year"].isin(target_years)]
        row_counts.append((panel_label, "1. grid: regions x target years", len(grid)))
        with_target = grid.dropna(subset=["youth_unemp_rate_15_29"]).reset_index(drop=True)
        row_counts.append((panel_label, "2. target published", len(with_target)))
        suppressed = grid["youth_unemp_rate_15_29"].isna()
        print(f"  {panel_label}: {len(grid)} region-years in the grid, {len(with_target)} with a target, "
              f"{suppressed.sum()} dropped ({has_flag(grid.loc[suppressed, 'target_flag'], 'u').sum()} of them "
              f"suppressed by Eurostat for low reliability)")
        return with_target

    stage1_rows = start_panel(STAGE1_TARGET_YEARS, "stage 1")
    stage2_rows = start_panel(STAGE2_TARGET_YEARS, "stage 2")
    print("  stage 1 rows per target year: "
          + ", ".join(f"{year}: {count}" for year, count in stage1_rows["year"].value_counts().sort_index().items()))
    regions_never_in_panel = sorted(set(regions) - set(stage1_rows["geo"]))
    print(f"  regions with no target value in any year (never in the panel): {regions_never_in_panel}")

    # ---- Rule 6(b): 30% missing rule, before imputation -------------------------
    print_section("RULE 8(b): MISSING SHARE PER FEATURE, BEFORE IMPUTATION (30% RULE)")
    feature_indicators = [ind for ind in INDICATORS if ind["role"] in ("feature", "feature_stage2")]

    def lagged_values_on_rows(matrix: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
        """Value of the matrix in year t-1 for each (geo, year=t) row."""
        lagged = matrix_to_long(matrix, "lagged_value")
        lagged["year"] = lagged["year"] + 1
        return rows[["geo", "year"]].merge(lagged, on=["geo", "year"], how="left")["lagged_value"].to_numpy()

    missing_rule_rows = []
    for indicator in feature_indicators:
        name = indicator["name"]
        # Stage 2 features exist only from 2023, so their rule is evaluated on the Stage 2 rows.
        evaluation_rows = stage2_rows if indicator["role"] == "feature_stage2" else stage1_rows
        lagged_feature = lagged_values_on_rows(harmonised[name]["values"], evaluation_rows)
        lagged_origin = lagged_values_on_rows(harmonised[name]["origin"], evaluation_rows)
        missing_pct = 100 * np.mean(pd.isna(lagged_feature))
        no_nuts2_value_pct = 100 * np.mean(~np.isin(lagged_origin, ["NUTS2"]))
        fails_rule = missing_pct > MISSING_SHARE_LIMIT_PCT
        decision, reason = FEATURE_DECISIONS.get(name, ("keep", "passes the 30% rule"))
        if fails_rule and name not in FEATURE_DECISIONS:
            raise SystemExit(
                f"Feature '{name}' is missing for {missing_pct:.1f}% of region-years (> 30%) and has no "
                f"decision in FEATURE_DECISIONS. Record a decision there before dropping or keeping it."
            )
        missing_rule_rows.append({
            "feature": name, "evaluated_on": "stage 2 rows" if indicator["role"] == "feature_stage2" else "stage 1 rows",
            "region_years": len(evaluation_rows),
            "without_own_nuts2_value_pct": round(no_nuts2_value_pct, 1),
            "missing_after_fill_pct": round(missing_pct, 1),
            "fails_30pct_rule": "yes" if fails_rule else "no",
            "decision": decision, "reason": reason,
        })
    missing_rule = pd.DataFrame(missing_rule_rows).sort_values("missing_after_fill_pct", ascending=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(missing_rule.to_string(index=False))
    save_table(missing_rule, "tab_05_missing_rule_30pct", float_format="%.1f")

    dropped_features = [name for name, (decision, _) in FEATURE_DECISIONS.items() if decision == "drop"]
    kept_indicators = [ind for ind in feature_indicators if ind["name"] not in dropped_features]
    stage1_indicators = [ind for ind in kept_indicators if ind["role"] == "feature"]
    stage2_only_indicators = [ind for ind in kept_indicators if ind["role"] == "feature_stage2"]
    print(f"\n  Features that fail the 30% rule: "
          f"{missing_rule.loc[missing_rule['fails_30pct_rule'] == 'yes', 'feature'].tolist()}")
    print(f"  Dropped (decisions recorded in FEATURE_DECISIONS): {dropped_features}")
    print(f"  Kept: {len(stage1_indicators)} Stage 1 features + {len(stage2_only_indicators)} Stage 2 additions")

    # Missing-value matrix by country (kept features, Stage 1 rows, before imputation).
    country_of_row = stage1_rows["geo"].str[:2]
    missing_by_country = pd.DataFrame({
        ind["name"]: pd.Series(pd.isna(lagged_values_on_rows(harmonised[ind["name"]]["values"], stage1_rows)))
        .groupby(country_of_row.to_numpy()).mean() * 100
        for ind in stage1_indicators
    }).round(1)
    missing_by_country.insert(0, "region_years", country_of_row.value_counts().sort_index())
    missing_by_country.index.name = "country"
    print("\n  Missing share (%) by country and feature, Stage 1 rows, after the granularity fill and "
          "before imputation (features with no gap anywhere are not shown):")
    features_with_gaps = [col for col in missing_by_country.columns[1:] if missing_by_country[col].max() > 0]
    with pd.option_context("display.width", 300, "display.max_columns", 40):
        print(missing_by_country[["region_years"] + features_with_gaps].to_string())
    save_table(missing_by_country.reset_index(), "tab_06_missing_by_country", float_format="%.1f")

    # ---- Rule 6(c): imputation --------------------------------------------------
    print_section("RULE 8(c): IMPUTATION (interpolation, country-year median, carry forward)")
    imputation_log_parts = [derived_density_cells]
    imputation_summary_rows = []
    for indicator in kept_indicators:
        name = indicator["name"]
        imputed_values, method = impute_feature_matrix(harmonised[name]["values"])
        harmonised[name]["values_imputed"] = imputed_values
        harmonised[name]["imputation_method"] = method
        # An imputed cell has no publication level of its own.
        harmonised[name]["origin_imputed"] = harmonised[name]["origin"].mask(method != "", "imputed")

        # Years in which the feature is actually used: Stage 2 additions exist only from 2023.
        first_used_year = STAGE2_FIRST_FEATURE_YEAR if indicator["role"] == "feature_stage2" else FIRST_FEATURE_YEAR
        used_years = [year for year in PANEL_YEARS if year >= first_used_year]
        method_long = matrix_to_long(method, "method")
        method_long = method_long[(method_long["method"] != "") & (method_long["year"] >= first_used_year)]
        method_long["indicator"] = name
        imputation_log_parts.append(method_long)
        method_counts = method_long["method"].value_counts()
        still_missing = imputed_values[used_years].isna().sum().sum()
        imputation_summary_rows.append({
            "feature": name, "years": f"{used_years[0]}-{used_years[-1]}",
            "cells": imputed_values[used_years].size,
            "interpolated": method_counts.get("interpolated", 0),
            "country_year_median": method_counts.get("country_year_median", 0),
            "carried_forward": method_counts.get("carried_forward", 0),
            "still_missing": still_missing,
        })
    imputation_summary = pd.DataFrame(imputation_summary_rows)
    imputation_summary["imputed_pct"] = (
        100 * imputation_summary[["interpolated", "country_year_median", "carried_forward"]].sum(axis=1)
        / imputation_summary["cells"]
    ).round(1)
    print(imputation_summary.to_string(index=False))
    save_table(imputation_summary, "tab_08_imputation_summary", float_format="%.1f")

    imputation_log = pd.concat(imputation_log_parts, ignore_index=True)[["geo", "year", "indicator", "method"]]
    imputation_log = imputation_log.rename(columns={"year": "indicator_year"}).sort_values(
        ["indicator", "geo", "indicator_year"]
    )
    imputation_log.to_csv(PROCESSED_DATA_DIR / "imputation_log.csv", index=False)
    print(f"  saved data/processed/imputation_log.csv ({len(imputation_log)} imputed or derived cells)")

    # ---- Rules 7 and 8: transformation and lag-1 feature table ------------------
    print_section("RULES 6, 7 AND 9: LOG TRANSFORMS, LAG-1 FEATURES, LEAKAGE CHECK")

    def build_lagged_feature_table(indicators: list[dict]) -> pd.DataFrame:
        """Wide table (geo, year=t) of features observed in t-1, with granularity and imputation info."""
        lagged_table = None
        imputed_flags = {}
        for indicator in indicators:
            name = indicator["name"]
            feature_name = final_feature_name(indicator)
            values = harmonised[name]["values_imputed"]
            if indicator.get("log"):
                values = np.log(values)   # natural log; all three variables are strictly positive
            feature_long = matrix_to_long(values, f"{feature_name}_lag1")

            origin = harmonised[name]["origin_imputed"]
            # A granularity column is written only when the feature is not at NUTS 2 everywhere.
            observed_levels = set(pd.unique(origin[feature_years].to_numpy().ravel())) - {"", "NUTS2", "imputed"}
            if observed_levels or name == "ai_ent_share":
                granularity_column = "ai_granularity_lag1" if name == "ai_ent_share" else f"{feature_name}_lag1_granularity"
                feature_long = feature_long.merge(matrix_to_long(origin, granularity_column), on=["geo", "year"])

            is_imputed = matrix_to_long(harmonised[name]["imputation_method"] != "", f"{feature_name}_lag1")
            imputed_flags[f"{feature_name}_lag1"] = is_imputed.set_index(["geo", "year"])[f"{feature_name}_lag1"]
            lagged_table = feature_long if lagged_table is None else lagged_table.merge(feature_long, on=["geo", "year"])

        # Row-level imputation flags: how many and which features of the row were imputed.
        imputed_matrix = pd.DataFrame(imputed_flags)
        imputed_info = pd.DataFrame({
            "n_features_imputed": imputed_matrix.sum(axis=1).astype(int),
            "imputed_features": imputed_matrix.apply(
                lambda row: ";".join(column for column, flag in row.items() if flag), axis=1
            ),
        }).reset_index()
        lagged_table = lagged_table.merge(imputed_info, on=["geo", "year"])
        lagged_table["year"] = lagged_table["year"] + 1   # value observed in t-1 belongs to target year t
        return lagged_table

    # Lagged target (autoregressive specification) and robustness target: never imputed or filled.
    autoregressive_lags = matrix_to_long(target["values"], "youth_unemp_rate_15_29_lag1").merge(
        matrix_to_long(harmonised["youth_unemp_rate_15_24"]["values"], "youth_unemp_rate_15_24_lag1"),
        on=["geo", "year"],
    )
    autoregressive_lags["year"] = autoregressive_lags["year"] + 1
    robustness_target = matrix_to_long(
        harmonised["youth_unemp_rate_15_24"]["values"], "robustness_target_youth_unemp_rate_15_24"
    ).merge(
        matrix_to_long(harmonised["youth_unemp_rate_15_24"]["flags"], "robustness_target_flag"), on=["geo", "year"]
    )
    region_info = lookup[["code", "name", "country", "country_name"]].rename(
        columns={"code": "geo", "name": "region_name"}
    )

    def assemble_panel(rows: pd.DataFrame, indicators: list[dict], panel_label: str) -> pd.DataFrame:
        print(f"\n  --- {panel_label} ---")
        panel = rows.merge(region_info, on="geo", how="left", validate="m:1")
        panel["covid_flag"] = panel["year"].isin(COVID_TARGET_YEARS).astype(int)
        panel["target_low_reliability"] = has_flag(panel["target_flag"], "u").astype(int)
        panel["target_series_break"] = has_flag(panel["target_flag"], "b").astype(int)
        panel = merge_and_report(panel, robustness_target, "robustness target 15-24, same year")
        panel = merge_and_report(panel, autoregressive_lags, "lagged target (t-1), not imputed")
        panel = merge_and_report(panel, build_lagged_feature_table(indicators), "lag-1 features")

        lagged_feature_columns = [f"{final_feature_name(ind)}_lag1" for ind in indicators]
        row_counts.append((panel_label, "3. lagged target available (needed by persistence baseline and AR models)",
                           int(panel["youth_unemp_rate_15_29_lag1"].notna().sum())))
        complete_rows = panel[lagged_feature_columns].notna().all(axis=1)
        row_counts.append((panel_label, "4. all features available after imputation", int(complete_rows.sum())))
        row_counts.append((panel_label, "5. lagged target and all features available (common modelling sample)",
                           int((complete_rows & panel["youth_unemp_rate_15_29_lag1"].notna()).sum())))
        print(f"  {panel_label}: {len(panel)} rows, {panel['geo'].nunique()} regions, "
              f"{int((~complete_rows).sum())} rows with a feature still missing after imputation")

        id_columns = ["geo", "region_name", "country", "country_name", "year", "covid_flag"]
        target_columns = ["youth_unemp_rate_15_29", "target_flag", "target_low_reliability", "target_series_break",
                          "robustness_target_youth_unemp_rate_15_24", "robustness_target_flag",
                          "youth_unemp_rate_15_29_lag1", "youth_unemp_rate_15_24_lag1"]
        granularity_columns = [col for col in panel.columns if col.endswith("_granularity") or col == "ai_granularity_lag1"]
        ordered_columns = (id_columns + target_columns + lagged_feature_columns + granularity_columns
                           + ["n_features_imputed", "imputed_features"])
        return panel[ordered_columns].sort_values(["geo", "year"]).reset_index(drop=True)

    panel_stage1 = assemble_panel(stage1_rows, stage1_indicators, "stage 1")
    panel_stage2 = assemble_panel(stage2_rows, stage1_indicators + stage2_only_indicators, "stage 2")

    # Forward-prediction rows: 2025 features for every region, target year 2026 (no target yet).
    forecast_rows = pd.DataFrame({"geo": regions, "year": FORECAST_TARGET_YEAR}).merge(region_info, on="geo")
    forecast_rows["covid_flag"] = 0
    forecast_rows = merge_and_report(forecast_rows, autoregressive_lags, "forecast 2026: lagged target (2025)")
    forecast_rows = merge_and_report(
        forecast_rows, build_lagged_feature_table(stage1_indicators + stage2_only_indicators),
        "forecast 2026: 2025 features",
    )

    # Rule 9: leakage check on the column names of the modelling tables.
    forbidden_fragments = ["neet", "ratio"]
    for panel_name, panel in (("panel_stage1", panel_stage1), ("panel_stage2", panel_stage2)):
        predictor_columns = [col for col in panel.columns if col.endswith("_lag1")]
        # Unemployment columns may only be: the target, the robustness target, lagged
        # values, or the granularity flag of a lagged value.
        same_year_columns = [col for col in panel.columns if "unemp" in col
                             and not col.endswith(("_lag1", "_lag1_granularity"))
                             and col not in ("youth_unemp_rate_15_29", "robustness_target_youth_unemp_rate_15_24")]
        leaking = [col for col in panel.columns if any(fragment in col for fragment in forbidden_fragments)]
        assert not same_year_columns and not leaking, f"leakage check failed: {same_year_columns + leaking}"
        print(f"  leakage check {panel_name}: {len(predictor_columns)} predictors, all observed in t-1; "
              f"no NEET, no same-year unemployment, no unemployment ratio")

    panel_stage1.to_csv(PROCESSED_DATA_DIR / "panel_stage1.csv", index=False)
    panel_stage2.to_csv(PROCESSED_DATA_DIR / "panel_stage2.csv", index=False)
    forecast_rows.to_csv(PROCESSED_DATA_DIR / "panel_stage2_forecast_2026.csv", index=False)
    print(f"\n  saved panel_stage1.csv {panel_stage1.shape}, panel_stage2.csv {panel_stage2.shape}, "
          f"panel_stage2_forecast_2026.csv {forecast_rows.shape}")

    # ---- Row counts, flags, granularity shares ----------------------------------
    print_section("ROW COUNTS AFTER EACH STEP")
    row_count_table = pd.DataFrame(row_counts, columns=["panel", "step", "rows"])
    print(row_count_table.to_string(index=False))
    save_table(row_count_table, "tab_09_panel_row_counts")

    print_section("RULE 5: EUROSTAT FLAGS ON THE TARGET")
    flag_rows = []
    for panel_label, panel in (("stage 1 (2016-2025)", panel_stage1), ("stage 2 (2024-2025)", panel_stage2)):
        flag_rows.append({
            "panel": panel_label, "region_years": len(panel),
            "low_reliability_u": int(panel["target_low_reliability"].sum()),
            "low_reliability_u_pct": round(100 * panel["target_low_reliability"].mean(), 1),
            "break_in_series_b": int(panel["target_series_break"].sum()),
            "break_in_series_b_pct": round(100 * panel["target_series_break"].mean(), 1),
            "definition_differs_d": int(has_flag(panel["target_flag"], "d").sum()),
            "no_flag": int((panel["target_flag"].fillna("") == "").sum()),
        })
    target_flags = pd.DataFrame(flag_rows)
    print(target_flags.to_string(index=False))
    print("  flags per target year (stage 1): "
          + panel_stage1.groupby("year")[["target_low_reliability", "target_series_break"]].sum().to_string().replace("\n", "\n    "))
    save_table(target_flags, "tab_10_target_flags", float_format="%.1f")

    print_section("RULE 4: SHARE OF REGION-YEARS PER TERRITORIAL LEVEL (for the limitations section)")
    granularity_rows = []
    for panel_label, panel in (("stage 1", panel_stage1), ("stage 2", panel_stage2)):
        for column in [col for col in panel.columns if col.endswith("_granularity") or col == "ai_granularity_lag1"]:
            shares = panel[column].value_counts(normalize=True) * 100
            granularity_rows.append({
                "panel": panel_label,
                "feature": column.replace("_granularity", "") if column != "ai_granularity_lag1" else "ai_ent_share_lag1",
                "region_years": len(panel),
                "NUTS2_pct": round(shares.get("NUTS2", 0), 1), "NUTS1_pct": round(shares.get("NUTS1", 0), 1),
                "national_pct": round(shares.get("national", 0), 1),
                "predecessor_region_pct": round(shares.get("predecessor", 0), 1),
                "imputed_pct": round(shares.get("imputed", 0), 1),
            })
    granularity_shares = pd.DataFrame(granularity_rows)
    print(granularity_shares.to_string(index=False))
    print("  (features without a row here are at NUTS 2 in every region-year)")
    save_table(granularity_shares, "tab_07_granularity_shares", float_format="%.1f")

    # ---- Rule 10: data dictionary ------------------------------------------------
    print_section("RULE 11: DATA DICTIONARY")
    indicator_by_feature_column = {f"{final_feature_name(ind)}_lag1": ind for ind in kept_indicators}
    missing_before_imputation = missing_rule.set_index("feature")["missing_after_fill_pct"]

    def describe_column(column: str) -> dict:
        in_stage1, in_stage2 = column in panel_stage1.columns, column in panel_stage2.columns
        panel = panel_stage1 if in_stage1 else panel_stage2
        entry = {"variable": column, "role": "", "source_code": "", "definition": "", "unit": "", "years": "",
                 "granularity": "", "transformation": "none",
                 "panels": "stage 1 and stage 2" if in_stage1 and in_stage2 else ("stage 1" if in_stage1 else "stage 2"),
                 "missing_before_imputation_pct": "", "imputed_pct": "",
                 "missing_in_panel_pct": round(100 * panel[column].isna().mean(), 1)}
        target_years = f"{panel['year'].min()}-{panel['year'].max()}"
        if column in indicator_by_feature_column:
            indicator = indicator_by_feature_column[column]
            granularity_column = "ai_granularity_lag1" if indicator["name"] == "ai_ent_share" else f"{column}_granularity"
            if granularity_column in panel.columns:
                shares = (panel[granularity_column].value_counts(normalize=True) * 100).round(1)
                granularity_text = "; ".join(f"{level} {share}%" for level, share in shares.items())
            else:
                granularity_text = "NUTS2 100%"
            entry.update({
                "role": "predictor (structural)" if indicator["role"] == "feature" else "predictor (Stage 2 extension)",
                "source_code": indicator["dataset"], "definition": indicator["definition"] + ", observed in year t-1",
                "unit": ("natural log of " if indicator.get("log") else "") + indicator["unit"],
                "years": f"{panel['year'].min() - 1}-{panel['year'].max() - 1} (as t-1)",
                "granularity": granularity_text,
                "transformation": "natural log, then lag 1" if indicator.get("log") else "lag 1",
                "missing_before_imputation_pct": missing_before_imputation[indicator["name"]],
                "imputed_pct": round(100 * panel["imputed_features"].fillna("").str.split(";").map(
                    lambda names: column in names).mean(), 1),
            })
            return entry
        fixed_descriptions = {
            "geo": ("identifier", "GISCO NUTS 2024", "NUTS 2 region code (NUTS 2024 classification)", "code"),
            "region_name": ("identifier", "GISCO NUTS 2024", "Region name in Latin script", "text"),
            "country": ("predictor (categorical)", "GISCO NUTS 2024", "Country code (first two letters of the NUTS code; EL = Greece)", "code"),
            "country_name": ("identifier", "GISCO NUTS 2024", "Country name", "text"),
            "year": ("predictor", "", "Target year t (features are observed in t-1)", "year"),
            "covid_flag": ("predictor", "", "1 if the target year is 2020 or 2021", "0/1"),
            "youth_unemp_rate_15_29": ("target", "lfst_r_lfu3rt", INDICATORS[0]["definition"] + ", year t", INDICATORS[0]["unit"]),
            "target_flag": ("flag", "lfst_r_lfu3rt", "Eurostat flag of the target value (u low reliability, b break in series, d definition differs)", "letters"),
            "target_low_reliability": ("flag", "lfst_r_lfu3rt", "1 if the target value carries flag u", "0/1"),
            "target_series_break": ("flag", "lfst_r_lfu3rt", "1 if the target value carries flag b", "0/1"),
            "robustness_target_youth_unemp_rate_15_24": ("robustness target (never a predictor)", "lfst_r_lfu3rt", "Youth unemployment rate age 15-24, year t; used only in the robustness check", "% of labour force 15-24"),
            "robustness_target_flag": ("flag", "lfst_r_lfu3rt", "Eurostat flag of the 15-24 value", "letters"),
            "youth_unemp_rate_15_29_lag1": ("predictor (autoregressive specification only)", "lfst_r_lfu3rt", "Target observed in year t-1; never imputed", "% of labour force 15-29"),
            "youth_unemp_rate_15_24_lag1": ("predictor (robustness check only)", "lfst_r_lfu3rt", "15-24 rate observed in year t-1; never imputed", "% of labour force 15-24"),
            "n_features_imputed": ("flag", "", "Number of predictors in the row whose value was imputed", "count"),
            "imputed_features": ("flag", "", "Names of the imputed predictors in the row, separated by ';' (cell-level detail in imputation_log.csv)", "text"),
        }
        if column in fixed_descriptions:
            role, source_code, definition, unit = fixed_descriptions[column]
            entry.update({"role": role, "source_code": source_code, "definition": definition, "unit": unit,
                          "years": target_years, "granularity": "NUTS2 100%" if source_code == "lfst_r_lfu3rt" else ""})
            if column.endswith("_lag1"):
                entry.update({"years": f"{panel['year'].min() - 1}-{panel['year'].max() - 1} (as t-1)", "transformation": "lag 1"})
        elif column.endswith("_granularity") or column == "ai_granularity_lag1":
            is_ai = column == "ai_granularity_lag1"
            entry.update({
                "role": "predictor for tree models (categorical) and limitation flag" if is_ai else "flag",
                "definition": "Territorial level of the published value behind "
                              + ("ai_ent_share_lag1" if is_ai else column.replace("_granularity", ""))
                              + ": NUTS2, NUTS1 or national parent, predecessor (old, larger NUTS 2 region) or imputed",
                "unit": "category", "years": f"{panel['year'].min() - 1}-{panel['year'].max() - 1} (as t-1)",
            })
        return entry

    all_columns = list(panel_stage1.columns) + [col for col in panel_stage2.columns if col not in panel_stage1.columns]
    data_dictionary = pd.DataFrame([describe_column(column) for column in all_columns])
    data_dictionary.to_csv(PROCESSED_DATA_DIR / "data_dictionary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 60, "display.max_rows", 200):
        print(data_dictionary[["variable", "role", "source_code", "unit", "transformation", "panels",
                               "missing_before_imputation_pct", "imputed_pct"]].to_string(index=False))
    print(f"\n  saved data/processed/data_dictionary.csv ({len(data_dictionary)} variables)")

    # Variables that were built but are not in the panels, for the record.
    print("\n  Not in the modelling tables: neet_rate_15_29 (descriptive only), "
          f"dropped features {dropped_features}.")


if __name__ == "__main__":
    main()
