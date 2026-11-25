"""Step 2: build the modelling panels (NUTS 2 region x year) from the cached Eurostat pulls.

Reads
    data/raw/<dataset_code>.csv                 written by 01_download_eurostat.py
    GISCO NUTS 2024 level-2 boundaries          downloaded once to data/raw/ (674 KB); the
                                                download is recorded in data/raw/pull_log.csv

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
    5  Eurostat flags: every flag stays in the raw files; the panels carry the flags of the
       target and of the 15-24 rate, which are counted (u = low reliability, b = break in series)
    6  missing values: (a) drop region-years without a target, (b) flag features missing
       for more than 30% of region-years, (c) impute the rest and log every imputed cell
    7  log-transform GDP per inhabitant, population density and total population
    8  lags: every feature enters as its value in t-1
    9  leakage: NEET, same-year unemployment and the unemployment ratio never enter the panels
   10  data dictionary: every panel column is described automatically

Row counts and missing values are printed wherever rows or values can get lost (every merge
onto the panel rows). Joins of two complete region x year grids cannot lose anything; they
are checked with an assertion instead (see join_grids).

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
    FORMER_NUTS1_OF_REGION,
    LATEST_TARGET_YEAR,
    MAX_CARRY_FORWARD_YEARS,
    MIN_REGIONS_FOR_MEDIAN,
    MISSING_SHARE_LIMIT_PCT,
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

PANEL_YEARS = list(range(FIRST_PULL_YEAR, LATEST_TARGET_YEAR + 1))   # indicator years kept: 2014 ... 2025
LAND_AREA_DATASET = "reg_area3"                    # land area in km2, for density = population / area
STAGE2_FIRST_FEATURE_YEAR = 2023                   # first year of the regional AI table
FEATURE_YEARS = [year for year in PANEL_YEARS if year >= FIRST_FEATURE_YEAR]   # 2015 ... 2025
TARGET_NAME = "youth_unemp_rate_15_29"
STAGE1_LABEL = f"stage 1 ({STAGE1_TARGET_YEARS[0]}-{STAGE1_TARGET_YEARS[-1]})"
STAGE2_LABEL = f"stage 2 ({STAGE2_TARGET_YEARS[0]}-{STAGE2_TARGET_YEARS[-1]})"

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
         definition="Population density (NUTS 2 rows of the table; computed as population / land area where not published)",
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
        "drop", "optional feature; not yet published for {latest_feature_year} in {countries_missing} countries and "
                "correlated {log_correlation_with_gdp:.2f} with GDP per inhabitant, both in logs "
                "(decision of 22 Nov 2026)"),
}
FEATURE_INDICATORS = [indicator for indicator in INDICATORS if indicator["role"] in ("feature", "feature_stage2")]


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


def join_grids(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    """Join two tables that hold the same (geo, year) keys, e.g. two region x year grids.

    Nothing can be lost or duplicated in such a join, so instead of printing counts it is
    checked: the keys must be unique on both sides and the row count must not change.
    """
    joined = left.merge(right, on=["geo", "year"], validate="1:1")
    assert len(joined) == len(left) == len(right), f"grid join changed the row count: {len(left)}, {len(right)} -> {len(joined)}"
    return joined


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
        response.raise_for_status()   # stop if the download fails; nothing is substituted
        GISCO_NUTS2_PATH.write_bytes(response.content)
        pd.DataFrame([{
            "code": "GISCO_NUTS_RG_20M_2024_LEVL_2", "pull_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "rows": "", "observations": "", "years_covered": "NUTS 2024", "geo_codes_count": "",
            "eurostat_last_update": "", "filters": "level 2 boundaries, 1:20 million, EPSG 4326",
        }]).to_csv(PULL_LOG_PATH, mode="a", index=False, header=not PULL_LOG_PATH.exists())
    else:
        print(f"  cached: {GISCO_NUTS2_PATH.name}")

    boundaries = gpd.read_file(GISCO_NUTS2_PATH)
    lookup = boundaries.loc[boundaries["NUTS_ID"].map(is_eu27_nuts2)].copy()
    lookup = pd.DataFrame({
        "code": lookup["NUTS_ID"],
        "name": lookup["NAME_LATN"].str.strip(),   # a few GISCO names carry a trailing space
        "country": lookup["CNTR_CODE"],
        "country_name": lookup["CNTR_CODE"].map(EU27_COUNTRY_NAMES),
        "level": lookup["LEVL_CODE"].astype(int),
        "nuts1_code": lookup["NUTS_ID"].str[:3],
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
    # left out so that no 2022 value is filled in from a national figure of another survey wave.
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
        source["flag"] = ""   # a ratio of several series has no single Eurostat flag
    else:
        source = select_series(datasets[indicator["dataset"]], indicator["select"]).copy()

    source = source[~source["geo"].isin(NUTS_UNKNOWN_REGION_CODES)]
    source["flag"] = source["flag"].fillna("")
    return apply_nuts_recodes(source)


# --------------------------------------------------------------------------- #
# Rules 2, 3 and 4: region x year matrices, predecessor fill, granularity fill
# --------------------------------------------------------------------------- #
def parent_matrices(all_values: pd.DataFrame, lookup: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Value and level of the NUTS 1 or national parent of every region in every year.

    The first published one of these is taken: the region's NUTS 1 unit, its former NUTS 1
    unit (Poland before NUTS 2016), the country. The level label says what territory the
    value covers, not which code it was published under:
      - a parent with exactly one NUTS 2 child covers the same territory as the child
        (Cyprus, Estonia, Latvia, Luxembourg, Malta; Berlin, Madrid, ...): 'NUTS2';
      - a NUTS 1 unit that contains all regions of its country (Denmark, Lithuania, ...)
        is the country: 'national'.
    """
    regions = lookup["code"].tolist()
    children_per_nuts1 = lookup["nuts1_code"].value_counts()
    children_per_country = lookup["country"].value_counts()
    parent_values = pd.DataFrame(np.nan, index=regions, columns=PANEL_YEARS)
    parent_levels = pd.DataFrame("", index=regions, columns=PANEL_YEARS).astype(object)
    for region in regions:
        nuts1_code, country = region[:3], region[:2]
        if children_per_nuts1[nuts1_code] == 1:
            nuts1_level = "NUTS2"
        elif children_per_nuts1[nuts1_code] == children_per_country[country]:
            nuts1_level = "national"
        else:
            nuts1_level = "NUTS1"
        candidates = [(nuts1_code, nuts1_level)]
        if region in FORMER_NUTS1_OF_REGION:
            candidates.append((FORMER_NUTS1_OF_REGION[region], "NUTS1"))
        candidates.append((country, "NUTS2" if children_per_country[country] == 1 else "national"))
        for parent_code, level in candidates:
            if parent_code not in all_values.index:
                continue
            take = parent_values.loc[region].isna() & all_values.loc[parent_code].notna()
            parent_values.loc[region, take] = all_values.loc[parent_code, take]
            parent_levels.loc[region, take] = level
    return parent_values, parent_levels


def harmonise_indicator(indicator: dict, source: pd.DataFrame, lookup: pd.DataFrame) -> dict:
    """Build the region x year matrices of one indicator on the NUTS 2024 region list.

    Returns a dict with
        values         float matrix, 244 regions x PANEL_YEARS
        flags          Eurostat flag of each published NUTS 2 value ('' otherwise)
        origin         where each value comes from: 'NUTS2', 'predecessor', 'NUTS1', 'national', or ''
        parent_values  value of the NUTS 1 or national parent in every year (features only);
                       used again by the imputation when too few regions are published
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
    parent_values, parent_levels = parent_matrices(all_values, lookup)
    for country, country_regions in lookup.groupby("country")["code"]:
        country_regions = country_regions.tolist()
        has_regional_value = values.loc[country_regions].notna().any(axis=0)   # per year
        regional_years = [year for year in PANEL_YEARS if has_regional_value[year]]
        for year in PANEL_YEARS:
            if indicator["fill"] == "structural":
                # Fill only years in which the country publishes nothing at NUTS 2 and which
                # lie before its first regional year (or the country never reports regionally).
                # A gap year after the first regional year is filled later with the region's
                # own last value (rule 6c), not with the parent value.
                if has_regional_value[year] or (regional_years and year > regional_years[0]):
                    continue
            for region in country_regions:
                if pd.isna(values.at[region, year]) and pd.notna(parent_values.at[region, year]):
                    values.at[region, year] = parent_values.at[region, year]
                    origin.at[region, year] = parent_levels.at[region, year]
    return {"values": values, "flags": flags, "origin": origin, "parent_values": parent_values}


def load_land_area(lookup: pd.DataFrame) -> pd.Series:
    """Latest published land area in km2 of every region (Eurostat reg_area3)."""
    area_long = read_raw_dataset_long(LAND_AREA_DATASET).dropna(subset=["value"])
    area_long = apply_nuts_recodes(area_long[["geo", "period", "value", "flag"]])
    latest_area = area_long.sort_values("period").groupby("geo")["value"].last()
    return latest_area.reindex(lookup["code"].tolist())


def derive_density(harmonised: dict, lookup: pd.DataFrame) -> pd.DataFrame:
    """Fill unpublished population density with population / area; return the derived cells.

    demo_r_d3dens has no NUTS 2 value for some region-years (two Croatian regions, the new
    Portuguese regions before 2023, every region in the latest year). Density is by
    definition population / area, so it is computed from published figures of the same
    region instead of being imputed, and the cells are marked 'derived'.

    The area of a region is the one implied by its own latest published density
    (population / density of that year), so that a computed value continues the published
    series without a jump and refers to the region's current boundaries. A region with no
    published density in any year takes Eurostat's land area (reg_area3).
    """
    density = harmonised["population_density"]["values"]
    population = harmonised["population_total"]["values"]
    implied_area = (population / density).ffill(axis=1).iloc[:, -1]      # latest year with both figures
    land_area = load_land_area(lookup)

    # How close is Eurostat's land area to the area implied by its own density?
    relative_gap = ((land_area - implied_area) / implied_area).abs().dropna()
    regions_without_density = implied_area.index[implied_area.isna()].tolist()
    print(f"  density: area implied by the latest published density available for {implied_area.notna().sum()} "
          f"regions; Eurostat's land area differs from it by a median of {100 * relative_gap.median():.2f}% "
          f"(largest {100 * relative_gap.max():.1f}%)")
    print(f"  density: land area used for {len(regions_without_density)} regions with no published "
          f"density in any year: {regions_without_density}")

    derived_density = population.div(implied_area.fillna(land_area), axis=0)
    is_derived = density.isna() & derived_density.notna()
    harmonised["population_density"]["values"] = density.fillna(derived_density)
    harmonised["population_density"]["origin"] = harmonised["population_density"]["origin"].mask(is_derived, "derived")

    derived_cells = matrix_to_long(is_derived, "is_derived")
    derived_cells = derived_cells[derived_cells["is_derived"]].drop(columns="is_derived")
    derived_cells["indicator"] = "population_density"
    derived_cells["method"] = "derived_population_over_area"
    print(f"  density: {len(derived_cells)} region-years computed as population / area "
          f"({(derived_cells['year'] == PANEL_YEARS[-1]).sum()} of them for {PANEL_YEARS[-1]}, which Eurostat has "
          f"not published yet)")
    return derived_cells


# --------------------------------------------------------------------------- #
# Rule 6(c): imputation
# --------------------------------------------------------------------------- #
IMPUTATION_METHODS = ["carried_forward_in_gap", "country_year_median", "parent_value", "carried_forward",
                      "carried_forward_estimate"]


def impute_feature_matrix(values: pd.DataFrame, parent_values: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute one feature matrix (regions x years) and return (imputed values, method per cell).

    Order of the steps:
      1. a gap inside the series of a region (between two published years) takes the
         region's last published value, if that is at most MAX_CARRY_FORWARD_YEARS years
         old. Gaps are not interpolated: an interpolated value of year t-1 would contain
         the value of year t or later, which a forecaster does not have (decision of
         25 November 2026);
      2. median of the values observed in the same country and year, if at least
         MIN_REGIONS_FOR_MEDIAN regions of the country are observed in that year;
      3. where only one or two regions of the country are observed in that year, the
         published value of the NUTS 1 or national parent instead (a median of one or two
         regions says little about the others);
      4. end of the series: the region's last published value again, at most
         MAX_CARRY_FORWARD_YEARS years old (for years that are not published yet anywhere
         in the country);
      5. a cell that is still empty (no region of the country published that year and the
         region's own value is too old) takes the published NUTS 1 or national value;
      6. last resort, where that does not exist either (the year is not published at any
         level yet): the latest value from the steps above, carried forward under the same
         limit. Only here is a carried value an estimate rather than a published figure.
    """
    country_of_region = pd.Series([code[:2] for code in values.index], index=values.index)
    last_published_value = values.ffill(axis=1, limit=MAX_CARRY_FORWARD_YEARS)
    inside_series = values.ffill(axis=1).notna() & values.bfill(axis=1).notna()   # a published year on both sides

    observed_by_country = values.groupby(country_of_region)
    regions_observed = observed_by_country.transform("count")
    country_year_median = observed_by_country.transform("median").where(regions_observed >= MIN_REGIONS_FOR_MEDIAN)
    # The parent value replaces the median only where one or two regions are published. Where
    # no region is published at all (latest years), the region's own last value is the
    # better guess and step 4 applies.
    parent_if_few_regions = parent_values.where((regions_observed >= 1) & (regions_observed < MIN_REGIONS_FOR_MEDIAN))

    filled = values.copy()
    method = pd.DataFrame("", index=values.index, columns=values.columns).astype(object)
    for step_name, step_values in (("carried_forward_in_gap", last_published_value.where(inside_series)),
                                   ("country_year_median", country_year_median),
                                   ("parent_value", parent_if_few_regions),
                                   ("carried_forward", last_published_value),
                                   ("parent_value", parent_values)):
        before_step = filled
        filled = before_step.fillna(step_values)
        method = method.mask(before_step.isna() & filled.notna(), step_name)
    completed = filled.ffill(axis=1, limit=MAX_CARRY_FORWARD_YEARS)
    method = method.mask(filled.isna() & completed.notna(), "carried_forward_estimate")
    return completed, method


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
# Steps of the pipeline (called in this order by main)
# --------------------------------------------------------------------------- #
def load_datasets() -> dict[str, pd.DataFrame]:
    """Rule 1: read every raw pull that an indicator needs, in long format."""
    dataset_codes = sorted({code for indicator in INDICATORS for code in indicator["dataset"].split(" + ")})
    datasets = {}
    for code in dataset_codes:
        dataset_long = read_raw_dataset_long(code)
        dataset_long["year"] = dataset_long["period"].str[:4].astype(int)
        datasets[code] = dataset_long
        print(f"  {code:18s} {len(dataset_long):6d} long rows, {dataset_long['value'].notna().sum():6d} with a value, "
              f"{dataset_long['geo'].nunique():4d} geo codes")
    return datasets


def harmonise_all_indicators(datasets: dict, lookup: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Rules 2 to 4 for every indicator; returns the matrices and the derived density cells."""
    harmonised = {}
    for indicator in INDICATORS:
        source = build_indicator_source(indicator, datasets)
        harmonised[indicator["name"]] = harmonise_indicator(indicator, source, lookup)
    derived_density_cells = derive_density(harmonised, lookup)

    coverage_rows = []
    for indicator in INDICATORS:
        origin = harmonised[indicator["name"]]["origin"][FEATURE_YEARS]
        level_counts = pd.Series(origin.to_numpy().ravel()).value_counts()
        coverage_rows.append({
            "indicator": indicator["name"], "fill_rule": indicator["fill"],
            "cells": origin.size,
            "NUTS2": level_counts.get("NUTS2", 0), "derived": level_counts.get("derived", 0),
            "predecessor": level_counts.get("predecessor", 0),
            "NUTS1": level_counts.get("NUTS1", 0), "national": level_counts.get("national", 0),
            "missing": level_counts.get("", 0),
        })
    coverage = pd.DataFrame(coverage_rows)
    print(f"\n  Region-year cells per indicator, {FEATURE_YEARS[0]}-{FEATURE_YEARS[-1]} "
          f"({len(lookup)} regions x {len(FEATURE_YEARS)} years = {len(lookup) * len(FEATURE_YEARS)} cells):")
    print(coverage.to_string(index=False))
    return harmonised, derived_density_cells


def save_region_year_indicators(harmonised: dict, lookup: pd.DataFrame) -> None:
    """Every indicator in its own year, before lagging and imputation (descriptive use only)."""
    region_year = join_grids(
        matrix_to_long(harmonised[TARGET_NAME]["values"], TARGET_NAME),
        matrix_to_long(harmonised[TARGET_NAME]["flags"], f"{TARGET_NAME}_flag"))
    for indicator in INDICATORS[1:]:
        region_year = join_grids(region_year, matrix_to_long(harmonised[indicator["name"]]["values"], indicator["name"]))
    region_year = join_grids(region_year, matrix_to_long(harmonised["ai_ent_share"]["origin"], "ai_granularity"))
    region_year = lookup[["code", "name", "country"]].rename(columns={"code": "geo", "name": "region_name"}).merge(
        region_year, on="geo", validate="1:m"
    ).sort_values(["geo", "year"])
    region_year.to_csv(PROCESSED_DATA_DIR / "region_year_indicators.csv", index=False)
    print(f"\n  saved data/processed/region_year_indicators.csv ({len(region_year)} rows; descriptive use only)")


def start_panel(target_long: pd.DataFrame, target_years: list[int], panel_label: str, row_counts: list) -> pd.DataFrame:
    """Rule 6(a): the region-years of one panel that have a published target."""
    grid = target_long[target_long["year"].isin(target_years)]
    row_counts.append((panel_label, "1. grid: regions x target years", len(grid)))
    with_target = grid.dropna(subset=[TARGET_NAME]).reset_index(drop=True)
    row_counts.append((panel_label, "2. target published", len(with_target)))
    suppressed = grid[TARGET_NAME].isna()
    print(f"  {panel_label}: {len(grid)} region-years in the grid, {len(with_target)} with a target, "
          f"{suppressed.sum()} dropped ({has_flag(grid.loc[suppressed, 'target_flag'], 'u').sum()} of them "
          f"suppressed by Eurostat for low reliability)")
    return with_target


def lagged_values_on_rows(matrix: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """Value of a region x year matrix in year t-1 for each (geo, year=t) row."""
    lagged = matrix_to_long(matrix, "lagged_value")
    lagged["year"] = lagged["year"] + 1
    return rows[["geo", "year"]].merge(lagged, on=["geo", "year"], how="left", validate="1:1")["lagged_value"].to_numpy()


def optional_income_facts(harmonised: dict) -> dict:
    """Numbers quoted in the decision on the optional household income feature."""
    income = harmonised["hh_disposable_income_pps"]["values"]
    gdp = harmonised["gdp_pps_per_inhabitant"]["values"]
    latest_feature_year = FEATURE_YEARS[-2]            # the last year that is a lag-1 feature of a target
    published_latest = income[latest_feature_year].notna()
    countries_with_value = {region[:2] for region in income.index[published_latest]}
    both = pd.DataFrame({"income": np.log(income[FEATURE_YEARS].stack()), "gdp": np.log(gdp[FEATURE_YEARS].stack())}).dropna()
    return {
        "latest_feature_year": latest_feature_year,
        "countries_missing": len({region[:2] for region in income.index} - countries_with_value),
        "log_correlation_with_gdp": both["income"].corr(both["gdp"]),
    }


def apply_missing_rule(harmonised: dict, stage1_rows: pd.DataFrame, stage2_rows: pd.DataFrame) -> pd.DataFrame:
    """Rule 6(b): missing share of every feature on the target rows, before imputation.

    Stops if a feature fails the 30% rule and no decision is recorded in FEATURE_DECISIONS.
    """
    reason_facts = optional_income_facts(harmonised)
    missing_rule_rows = []
    for indicator in FEATURE_INDICATORS:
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
                f"Feature '{name}' is missing for {missing_pct:.1f}% of region-years (> {MISSING_SHARE_LIMIT_PCT:.0f}%) and has no "
                f"decision in FEATURE_DECISIONS. Record a decision there before dropping or keeping it."
            )
        missing_rule_rows.append({
            "feature": name, "evaluated_on": "stage 2 rows" if indicator["role"] == "feature_stage2" else "stage 1 rows",
            "region_years": len(evaluation_rows),
            "without_own_nuts2_value_pct": round(no_nuts2_value_pct, 1),
            "missing_after_fill_pct": round(missing_pct, 1),
            "fails_30pct_rule": "yes" if fails_rule else "no",
            "decision": decision, "reason": reason.format(**reason_facts),
        })
    missing_rule = pd.DataFrame(missing_rule_rows).sort_values("missing_after_fill_pct", ascending=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(missing_rule.to_string(index=False))
    save_table(missing_rule, "tab_05_missing_rule_30pct", float_format="%.1f")
    return missing_rule


def save_missing_by_country(harmonised: dict, stage1_indicators: list[dict], stage1_rows: pd.DataFrame) -> None:
    """Missing-value matrix by country (kept features, Stage 1 rows, before imputation)."""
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


def impute_all_features(harmonised: dict, kept_indicators: list[dict], derived_density_cells: pd.DataFrame) -> None:
    """Rule 6(c) for every kept feature; adds the imputed matrices to 'harmonised' and saves the log."""
    imputation_log_parts = [derived_density_cells]
    imputation_summary_rows = []
    for indicator in kept_indicators:
        name = indicator["name"]
        imputed_values, method = impute_feature_matrix(harmonised[name]["values"], harmonised[name]["parent_values"])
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
        imputation_summary_rows.append({
            "feature": name, "years": f"{used_years[0]}-{used_years[-1]}",
            "cells": imputed_values[used_years].size,
            **{method_name: method_counts.get(method_name, 0) for method_name in IMPUTATION_METHODS},
            "still_missing": imputed_values[used_years].isna().sum().sum(),
        })
    imputation_summary = pd.DataFrame(imputation_summary_rows)
    imputation_summary["imputed_pct"] = (
        100 * imputation_summary[IMPUTATION_METHODS].sum(axis=1) / imputation_summary["cells"]
    ).round(1)
    print(imputation_summary.to_string(index=False))
    save_table(imputation_summary, "tab_08_imputation_summary", float_format="%.1f")

    imputation_log = pd.concat(imputation_log_parts, ignore_index=True)[["geo", "year", "indicator", "method"]]
    imputation_log = imputation_log.rename(columns={"year": "indicator_year"}).sort_values(
        ["indicator", "geo", "indicator_year"]
    )
    imputation_log.to_csv(PROCESSED_DATA_DIR / "imputation_log.csv", index=False)
    print(f"  saved data/processed/imputation_log.csv ({len(imputation_log)} imputed or derived cells)")


def build_lagged_feature_table(harmonised: dict, indicators: list[dict]) -> pd.DataFrame:
    """Rules 7 and 8: wide table (geo, year=t) of features observed in t-1, with granularity and imputation info."""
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
        observed_levels = set(pd.unique(origin[FEATURE_YEARS].to_numpy().ravel())) - {"", "NUTS2", "imputed"}
        if observed_levels or name == "ai_ent_share":
            granularity_column = "ai_granularity_lag1" if name == "ai_ent_share" else f"{feature_name}_lag1_granularity"
            feature_long = join_grids(feature_long, matrix_to_long(origin, granularity_column))

        is_imputed = matrix_to_long(harmonised[name]["imputation_method"] != "", f"{feature_name}_lag1")
        imputed_flags[f"{feature_name}_lag1"] = is_imputed.set_index(["geo", "year"])[f"{feature_name}_lag1"]
        lagged_table = feature_long if lagged_table is None else join_grids(lagged_table, feature_long)

    # Row-level imputation flags: how many and which features of the row were imputed.
    imputed_matrix = pd.DataFrame(imputed_flags)
    imputed_info = pd.DataFrame({
        "n_features_imputed": imputed_matrix.sum(axis=1).astype(int),
        "imputed_features": imputed_matrix.apply(
            lambda row: ";".join(column for column, flag in row.items() if flag), axis=1
        ),
    }).reset_index()
    lagged_table = join_grids(lagged_table, imputed_info)
    lagged_table["year"] = lagged_table["year"] + 1   # value observed in t-1 belongs to target year t
    return lagged_table


def build_target_side_tables(harmonised: dict, lookup: pd.DataFrame) -> dict:
    """Tables that are merged onto the panel rows besides the lag-1 features.

    The lagged target (autoregressive specification) and the 15-24 rate (robustness check)
    are never imputed or filled.
    """
    youth_15_24 = harmonised["youth_unemp_rate_15_24"]
    autoregressive_lags = join_grids(
        matrix_to_long(harmonised[TARGET_NAME]["values"], f"{TARGET_NAME}_lag1"),
        matrix_to_long(youth_15_24["values"], "youth_unemp_rate_15_24_lag1"))
    autoregressive_lags["year"] = autoregressive_lags["year"] + 1
    robustness_target = join_grids(
        matrix_to_long(youth_15_24["values"], "robustness_target_youth_unemp_rate_15_24"),
        matrix_to_long(youth_15_24["flags"], "robustness_target_flag"))
    region_info = lookup[["code", "name", "country", "country_name"]].rename(columns={"code": "geo", "name": "region_name"})
    return {"autoregressive_lags": autoregressive_lags, "robustness_target": robustness_target, "region_info": region_info}


def assemble_panel(rows: pd.DataFrame, lagged_features: pd.DataFrame, side_tables: dict, indicators: list[dict],
                   panel_label: str, row_counts: list) -> pd.DataFrame:
    """Merge everything onto the target rows of one panel and order the columns."""
    print(f"\n  --- {panel_label} ---")
    panel = rows.merge(side_tables["region_info"], on="geo", how="left", validate="m:1")
    print(f"  merge [region names]: {len(rows)} rows before, {len(panel)} after; "
          f"{int(panel['region_name'].isna().sum())} without a name")
    panel["covid_flag"] = panel["year"].isin(COVID_TARGET_YEARS).astype(int)
    panel["target_low_reliability"] = has_flag(panel["target_flag"], "u").astype(int)
    panel["target_series_break"] = has_flag(panel["target_flag"], "b").astype(int)
    panel = merge_and_report(panel, side_tables["robustness_target"], "robustness target 15-24, same year")
    panel = merge_and_report(panel, side_tables["autoregressive_lags"], "lagged target (t-1), not imputed")
    panel = merge_and_report(panel, lagged_features, "lag-1 features")

    lagged_feature_columns = [f"{final_feature_name(ind)}_lag1" for ind in indicators]
    complete_rows = panel[lagged_feature_columns].notna().all(axis=1)
    row_counts.append((panel_label, "3. all features available after imputation (rows of the panel file)",
                       int(complete_rows.sum())))
    row_counts.append((panel_label, "4. lagged target also published (modelling sample of every comparison)",
                       int((complete_rows & panel[f"{TARGET_NAME}_lag1"].notna()).sum())))
    print(f"  {panel_label}: {len(panel)} rows, {panel['geo'].nunique()} regions, "
          f"{int((~complete_rows).sum())} rows with a feature still missing after imputation")

    id_columns = ["geo", "region_name", "country", "country_name", "year", "covid_flag"]
    target_columns = [TARGET_NAME, "target_flag", "target_low_reliability", "target_series_break",
                      "robustness_target_youth_unemp_rate_15_24", "robustness_target_flag",
                      f"{TARGET_NAME}_lag1", "youth_unemp_rate_15_24_lag1"]
    ordered_columns = (id_columns + target_columns + lagged_feature_columns + granularity_columns_of(panel)
                       + ["n_features_imputed", "imputed_features"])
    return panel[ordered_columns].sort_values(["geo", "year"]).reset_index(drop=True)


def granularity_columns_of(panel: pd.DataFrame) -> list[str]:
    """Columns that record the territorial level of a feature value."""
    return [col for col in panel.columns if col.endswith("_granularity") or col == "ai_granularity_lag1"]


def check_leakage(panels: dict[str, pd.DataFrame]) -> None:
    """Rule 9: no NEET, no unemployment ratio and no same-year unemployment among the panel columns."""
    forbidden_fragments = ["neet", "ratio"]
    for panel_name, panel in panels.items():
        predictor_columns = [col for col in panel.columns if col.endswith("_lag1")]
        # Unemployment columns may only be: the target, the robustness target, lagged
        # values, or the granularity flag of a lagged value.
        same_year_columns = [col for col in panel.columns if "unemp" in col
                             and not col.endswith(("_lag1", "_lag1_granularity"))
                             and col not in (TARGET_NAME, "robustness_target_youth_unemp_rate_15_24")]
        leaking = [col for col in panel.columns if any(fragment in col for fragment in forbidden_fragments)]
        assert not same_year_columns and not leaking, f"leakage check failed: {same_year_columns + leaking}"
        print(f"  leakage check {panel_name}: {len(predictor_columns)} predictors, all observed in t-1; "
              f"no NEET, no same-year unemployment, no unemployment ratio")


def save_target_flag_table(panel_stage1: pd.DataFrame, panel_stage2: pd.DataFrame) -> None:
    """Rule 5: count the Eurostat flags on the target values of both panels."""
    flag_rows = []
    for panel_label, panel in ((STAGE1_LABEL, panel_stage1), (STAGE2_LABEL, panel_stage2)):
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


def save_granularity_shares(panel_stage1: pd.DataFrame, panel_stage2: pd.DataFrame) -> None:
    """Rule 4: share of region-years per territorial level, per feature (limitations section)."""
    granularity_rows = []
    for panel_label, panel in (("stage 1", panel_stage1), ("stage 2", panel_stage2)):
        for column in granularity_columns_of(panel):
            shares = panel[column].value_counts(normalize=True) * 100
            granularity_rows.append({
                "panel": panel_label,
                "feature": column.replace("_granularity", "") if column != "ai_granularity_lag1" else "ai_ent_share_lag1",
                "region_years": len(panel),
                "NUTS2_pct": round(shares.get("NUTS2", 0), 1), "NUTS1_pct": round(shares.get("NUTS1", 0), 1),
                "national_pct": round(shares.get("national", 0), 1),
                "predecessor_region_pct": round(shares.get("predecessor", 0), 1),
                "derived_pct": round(shares.get("derived", 0), 1),
                "imputed_pct": round(shares.get("imputed", 0), 1),
            })
    granularity_shares = pd.DataFrame(granularity_rows)
    print(granularity_shares.to_string(index=False))
    print("  (features without a row here are at NUTS 2 in every region-year)")
    save_table(granularity_shares, "tab_07_granularity_shares", float_format="%.1f")


# Role, source, definition and unit of the panel columns that are not lag-1 features.
FIXED_COLUMN_DESCRIPTIONS = {
    "geo": ("identifier", "GISCO NUTS 2024", "NUTS 2 region code (NUTS 2024 classification)", "code"),
    "region_name": ("identifier", "GISCO NUTS 2024", "Region name in Latin script", "text"),
    "country": ("predictor (categorical)", "GISCO NUTS 2024", "Country code (first two letters of the NUTS code; EL = Greece)", "code"),
    "country_name": ("identifier", "GISCO NUTS 2024", "Country name", "text"),
    "year": ("predictor", "derived", "Target year t (features are observed in t-1)", "year"),
    "covid_flag": ("predictor", "derived", "1 if the target year is 2020 or 2021", "0/1"),
    TARGET_NAME: ("target", "lfst_r_lfu3rt", INDICATORS[0]["definition"] + ", year t", INDICATORS[0]["unit"]),
    "target_flag": ("flag", "lfst_r_lfu3rt", "Eurostat flag of the target value (u low reliability, b break in series, d definition differs)", "letters"),
    "target_low_reliability": ("flag", "lfst_r_lfu3rt", "1 if the target value carries flag u", "0/1"),
    "target_series_break": ("flag", "lfst_r_lfu3rt", "1 if the target value carries flag b", "0/1"),
    "robustness_target_youth_unemp_rate_15_24": ("robustness target (never a predictor)", "lfst_r_lfu3rt", "Youth unemployment rate age 15-24, year t; used only in the robustness check", "% of labour force 15-24"),
    "robustness_target_flag": ("flag", "lfst_r_lfu3rt", "Eurostat flag of the 15-24 value", "letters"),
    f"{TARGET_NAME}_lag1": ("predictor (autoregressive specification only)", "lfst_r_lfu3rt", "Target observed in year t-1; never imputed", "% of labour force 15-29"),
    "youth_unemp_rate_15_24_lag1": ("predictor (robustness check only)", "lfst_r_lfu3rt", "15-24 rate observed in year t-1; never imputed", "% of labour force 15-24"),
    "n_features_imputed": ("flag", "derived", "Number of predictors in the row whose value was imputed", "count"),
    "imputed_features": ("flag", "derived", "Names of the imputed predictors in the row, separated by ';' (cell-level detail in imputation_log.csv)", "text"),
}


def describe_column(column: str, panel_stage1: pd.DataFrame, panel_stage2: pd.DataFrame,
                    indicator_by_feature_column: dict, missing_before_imputation: pd.Series) -> dict:
    """One row of the data dictionary."""
    in_stage1, in_stage2 = column in panel_stage1.columns, column in panel_stage2.columns
    panel = panel_stage1 if in_stage1 else panel_stage2
    entry = {"variable": column, "role": "", "source_code": "", "definition": "", "unit": "", "years": "",
             "granularity": "", "transformation": "none",
             "panels": "stage 1 and stage 2" if in_stage1 and in_stage2 else ("stage 1" if in_stage1 else "stage 2"),
             "missing_before_imputation_pct": "", "imputed_pct": "",
             "missing_in_panel_pct": round(100 * panel[column].isna().mean(), 1)}
    target_years = f"{panel['year'].min()}-{panel['year'].max()}"
    feature_years_text = f"{panel['year'].min() - 1}-{panel['year'].max() - 1} (as t-1)"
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
            "years": feature_years_text,
            "granularity": granularity_text,
            "transformation": "natural log, then lag 1" if indicator.get("log") else "lag 1",
            "missing_before_imputation_pct": missing_before_imputation[indicator["name"]],
            "imputed_pct": round(100 * panel["imputed_features"].fillna("").str.split(";").map(
                lambda names: column in names).mean(), 1),
        })
    elif column in FIXED_COLUMN_DESCRIPTIONS:
        role, source_code, definition, unit = FIXED_COLUMN_DESCRIPTIONS[column]
        entry.update({"role": role, "source_code": source_code, "definition": definition, "unit": unit,
                      "years": target_years,
                      "granularity": "NUTS2 100%" if source_code == "lfst_r_lfu3rt" else "not applicable"})
        if column.endswith("_lag1"):
            entry.update({"years": feature_years_text, "transformation": "lag 1"})
    elif column in granularity_columns_of(panel):
        is_ai = column == "ai_granularity_lag1"
        entry.update({
            "role": "predictor for tree models (categorical) and limitation flag" if is_ai else "flag",
            "source_code": "derived", "granularity": "not applicable",
            "definition": "Territorial level of the published value behind "
                          + ("ai_ent_share_lag1" if is_ai else column.replace("_granularity", ""))
                          + ": NUTS2, NUTS1 or national parent, predecessor (old, larger NUTS 2 region), "
                            "derived (computed from two published NUTS 2 figures) or imputed",
            "unit": "category", "years": feature_years_text,
        })
    return entry


def save_data_dictionary(panel_stage1: pd.DataFrame, panel_stage2: pd.DataFrame, kept_indicators: list[dict],
                         missing_rule: pd.DataFrame) -> None:
    """Rule 10: describe every panel column automatically."""
    indicator_by_feature_column = {f"{final_feature_name(ind)}_lag1": ind for ind in kept_indicators}
    missing_before_imputation = missing_rule.set_index("feature")["missing_after_fill_pct"]
    all_columns = list(panel_stage1.columns) + [col for col in panel_stage2.columns if col not in panel_stage1.columns]
    data_dictionary = pd.DataFrame([
        describe_column(column, panel_stage1, panel_stage2, indicator_by_feature_column, missing_before_imputation)
        for column in all_columns])
    data_dictionary.to_csv(PROCESSED_DATA_DIR / "data_dictionary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 60, "display.max_rows", 200):
        print(data_dictionary[["variable", "role", "source_code", "unit", "transformation", "panels",
                               "missing_before_imputation_pct", "imputed_pct"]].to_string(index=False))
    print(f"\n  saved data/processed/data_dictionary.csv ({len(data_dictionary)} variables)")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    row_counts = []   # (panel, step, rows)

    print_section("NUTS LOOKUP (GISCO NUTS 2024, level 2)")
    lookup = load_nuts_lookup()
    regions = lookup["code"].tolist()
    lookup.to_csv(PROCESSED_DATA_DIR / "nuts_lookup.csv", index=False)
    print(f"  {len(lookup)} EU27 NUTS 2 regions in {lookup['country'].nunique()} countries "
          f"-> data/processed/nuts_lookup.csv")

    print_section("RULE 1: RAW PULLS IN LONG FORMAT")
    datasets = load_datasets()

    print_section("RULE 3: NUTS 2 CODES PER DATASET VS NUTS 2024")
    report_geo_codes(datasets, lookup)

    print_section("RULES 2-4: REGION x YEAR MATRICES, PREDECESSOR AND GRANULARITY FILL")
    harmonised, derived_density_cells = harmonise_all_indicators(datasets, lookup)
    save_region_year_indicators(harmonised, lookup)

    print_section("RULE 6(a): REGION-YEARS WITH A PUBLISHED TARGET")
    target_long = join_grids(matrix_to_long(harmonised[TARGET_NAME]["values"], TARGET_NAME),
                             matrix_to_long(harmonised[TARGET_NAME]["flags"], "target_flag"))
    stage1_rows = start_panel(target_long, STAGE1_TARGET_YEARS, "stage 1", row_counts)
    stage2_rows = start_panel(target_long, STAGE2_TARGET_YEARS, "stage 2", row_counts)
    print("  stage 1 rows per target year: "
          + ", ".join(f"{year}: {count}" for year, count in stage1_rows["year"].value_counts().sort_index().items()))
    print(f"  regions with no target value in any year (never in the panel): {sorted(set(regions) - set(stage1_rows['geo']))}")

    print_section("RULE 6(b): MISSING SHARE PER FEATURE, BEFORE IMPUTATION (30% RULE)")
    missing_rule = apply_missing_rule(harmonised, stage1_rows, stage2_rows)
    dropped_features = [name for name, (decision, _) in FEATURE_DECISIONS.items() if decision == "drop"]
    kept_indicators = [ind for ind in FEATURE_INDICATORS if ind["name"] not in dropped_features]
    stage1_indicators = [ind for ind in kept_indicators if ind["role"] == "feature"]
    stage2_only_indicators = [ind for ind in kept_indicators if ind["role"] == "feature_stage2"]
    print(f"\n  Features that fail the 30% rule: "
          f"{missing_rule.loc[missing_rule['fails_30pct_rule'] == 'yes', 'feature'].tolist()}")
    print(f"  Dropped (decisions recorded in FEATURE_DECISIONS): {dropped_features}")
    print(f"  Kept: {len(stage1_indicators)} Stage 1 features + {len(stage2_only_indicators)} Stage 2 additions")
    save_missing_by_country(harmonised, stage1_indicators, stage1_rows)

    print_section("RULE 6(c): IMPUTATION (last published value, country-year median, parent value)")
    impute_all_features(harmonised, kept_indicators, derived_density_cells)

    print_section("RULES 7 TO 9: LOG TRANSFORMS, LAG-1 FEATURES, LEAKAGE CHECK")
    side_tables = build_target_side_tables(harmonised, lookup)
    stage1_features = build_lagged_feature_table(harmonised, stage1_indicators)
    stage2_features = build_lagged_feature_table(harmonised, stage1_indicators + stage2_only_indicators)
    panel_stage1 = assemble_panel(stage1_rows, stage1_features, side_tables, stage1_indicators, "stage 1", row_counts)
    panel_stage2 = assemble_panel(stage2_rows, stage2_features, side_tables, stage1_indicators + stage2_only_indicators,
                                  "stage 2", row_counts)

    # Forward-prediction rows: 2025 features for every region, target year 2026 (no target yet).
    forecast_rows = pd.DataFrame({"geo": regions, "year": FORECAST_TARGET_YEAR}).merge(
        side_tables["region_info"], on="geo", validate="1:1")
    forecast_rows["covid_flag"] = 0
    forecast_rows = merge_and_report(forecast_rows, side_tables["autoregressive_lags"],
                                     f"forecast {FORECAST_TARGET_YEAR}: lagged target ({FORECAST_TARGET_YEAR - 1})")
    forecast_rows = merge_and_report(forecast_rows, stage2_features,
                                     f"forecast {FORECAST_TARGET_YEAR}: {FORECAST_TARGET_YEAR - 1} features")
    check_leakage({"panel_stage1": panel_stage1, "panel_stage2": panel_stage2})

    panel_stage1.to_csv(PROCESSED_DATA_DIR / "panel_stage1.csv", index=False)
    panel_stage2.to_csv(PROCESSED_DATA_DIR / "panel_stage2.csv", index=False)
    forecast_rows.to_csv(PROCESSED_DATA_DIR / "panel_stage2_forecast_2026.csv", index=False)
    print(f"\n  saved panel_stage1.csv {panel_stage1.shape}, panel_stage2.csv {panel_stage2.shape}, "
          f"panel_stage2_forecast_2026.csv {forecast_rows.shape}")

    print_section("ROW COUNTS AFTER EACH STEP")
    row_count_table = pd.DataFrame(row_counts, columns=["panel", "step", "rows"]).sort_values(["panel", "step"])
    print(row_count_table.to_string(index=False))
    save_table(row_count_table, "tab_09_panel_row_counts")

    print_section("RULE 5: EUROSTAT FLAGS ON THE TARGET")
    save_target_flag_table(panel_stage1, panel_stage2)

    print_section("RULE 4: SHARE OF REGION-YEARS PER TERRITORIAL LEVEL (for the limitations section)")
    save_granularity_shares(panel_stage1, panel_stage2)

    print_section("RULE 10: DATA DICTIONARY")
    save_data_dictionary(panel_stage1, panel_stage2, kept_indicators, missing_rule)
    print("\n  Not in the modelling tables: neet_rate_15_29 (descriptive only), "
          f"dropped features {dropped_features}.")


if __name__ == "__main__":
    main()
