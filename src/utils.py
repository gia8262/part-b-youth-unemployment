"""Shared helpers for the Part B pipeline (youth unemployment in EU NUTS 2 regions).

Used by every numbered script in src/. Nothing here downloads or changes data on
import; the module only defines constants and small functions:

  - paths, the EU27 country list and the year windows of the design (see README.md);
  - geography: classify a Eurostat geo code (national / NUTS 1 / NUTS 2 / ...) and
    keep EU27 NUTS 2 regions only;
  - Eurostat format: melt the wide "<period>_value / <period>_flag" table returned
    by eurostat.get_data_df(flags=True) into long format (geo, period, value, flag),
    clean flag strings and test for single flag letters;
  - NUTS harmonisation: the mapping of old region codes to the NUTS 2024 codes;
  - the column names of the modelling panels (target, feature groups) and readable
    labels for tables and figures;
  - output: save every table as CSV and Markdown, read tables and summaries back,
    one figure style for all figures, captions.md, and the NUTS 2 map used by the
    descriptive and the map scripts.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------- #
# Paths (all relative to the repository root, so scripts run from anywhere)
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = REPO_ROOT / "data" / "processed"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures"
TABLES_DIR = REPO_ROOT / "outputs" / "tables"
PULL_LOG_PATH = RAW_DATA_DIR / "pull_log.csv"

# --------------------------------------------------------------------------- #
# Design constants (see "What the project does" in README.md)
# --------------------------------------------------------------------------- #
RANDOM_SEED = 42

# The team's research question, in its own words, and the one focused predictive question
# that the course brief asks for: the research question made testable (what is predicted,
# from what, how far ahead, and how the contribution of AI adoption is measured).
RESEARCH_QUESTION = ("How do the levels of digital and AI adoption, together with economic and education indicators, "
                     "predict youth unemployment in European regions?")
PREDICTIVE_QUESTION = ("Can a region's youth unemployment rate in year t be predicted from its digital adoption, "
                       "economic and education indicators observed in year t-1, and does adding enterprise AI "
                       "adoption and digital labour demand improve that prediction?")
# Existing analyses that were consulted (the course brief asks for them to be disclosed), with
# authors, year and link as given by the sources themselves (looked up on 26 November 2026).
EXISTING_ANALYSES = [
    "Paglialunga, E., Resce, G. and Zanoni, A. (2025), \"Predicting Regional Unemployment in the EU\", Economics & "
    "Statistics Discussion Paper 25/101, University of Molise, https://ideas.repec.org/p/mol/ecsdps/esdp25101.html "
    "(machine learning on 198 NUTS 2 regions, 2000-2019: tree-based models outperform regression).",
    "Celbiş, M. G. (2023), \"Unemployment in Rural Europe: A Machine Learning Perspective\", Applied Spatial Analysis "
    "and Policy 16, 1071-1095, https://doi.org/10.1007/s12061-022-09464-0 (individual-level data, tree ensembles, "
    "SHAP).",
    "Buarque, Casas, Fernández-Macías, González-Vázquez, Hynes, Kogler and Salotti (2026), \"The geography of "
    "artificial intelligence in European regions: innovation, exposure and use\", Regional Studies 60(1), "
    "https://publications.jrc.ec.europa.eu/repository/handle/JRC143682 (maps AI adoption across NUTS 2 regions, "
    "uses the same Eurostat table on enterprises using AI).",
    "OECD (2025), \"Emerging divides in the transition to artificial intelligence\", "
    "https://www.oecd.org/en/publications/emerging-divides-in-the-transition-to-artificial-intelligence_7376c776-en.html "
    "(regional AI adoption against regional innovation).",
    "Grigorescu, Alistar and Lincaru (2025), \"Digital Skills, Ethics, and Integrity: The Impact of Risky Internet "
    "Use, a Multivariate and Spatial Approach to Understanding NEET Vulnerability\", Systems 13(8), 649, "
    "https://doi.org/10.3390/systems13080649 (NEET and digital indicators, country level).",
    "Whelan, A., Staffa, E. and Banahan, C. (2023), \"Determinants of Regional Youth Employment\", Cowork4YOUTH "
    "project report, https://www.cedefop.europa.eu/files/determinants_of_regional_youth_employment.pdf "
    "(regional panel models for Greece, Ireland, Italy and Spain).",
    "Eurostat, Statistics Explained, \"Unemployment statistics at regional level\", "
    "https://ec.europa.eu/eurostat/statistics-explained/index.php/Unemployment_statistics_at_regional_level",
    "Eurostat, Statistics Explained, \"Digital society statistics at regional level\", "
    "https://ec.europa.eu/eurostat/statistics-explained/index.php/Digital_society_statistics_at_regional_level",
]

# Eurostat uses EL (not GR) for Greece.
EU27_COUNTRY_CODES = [
    "AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "EL", "ES", "FI", "FR", "HR", "HU",
    "IE", "IT", "LT", "LU", "LV", "MT", "NL", "PL", "PT", "RO", "SE", "SI", "SK",
]
EU27_COUNTRY_NAMES = {
    "AT": "Austria", "BE": "Belgium", "BG": "Bulgaria", "CY": "Cyprus", "CZ": "Czechia",
    "DE": "Germany", "DK": "Denmark", "EE": "Estonia", "EL": "Greece", "ES": "Spain",
    "FI": "Finland", "FR": "France", "HR": "Croatia", "HU": "Hungary", "IE": "Ireland",
    "IT": "Italy", "LT": "Lithuania", "LU": "Luxembourg", "LV": "Latvia", "MT": "Malta",
    "NL": "Netherlands", "PL": "Poland", "PT": "Portugal", "RO": "Romania", "SE": "Sweden",
    "SI": "Slovenia", "SK": "Slovakia",
}

# Features are observed in t-1 and the target in t, so pulls start one year before
# the first feature year (2015), so that a gap in 2015 can take the value of 2014.
FIRST_PULL_YEAR = 2014
FIRST_FEATURE_YEAR = 2015
LATEST_TARGET_YEAR = 2025                       # latest year with published unemployment rates
STAGE1_TARGET_YEARS = list(range(FIRST_FEATURE_YEAR + 1, LATEST_TARGET_YEAR + 1))   # 2016 ... 2025
STAGE2_TARGET_YEARS = [LATEST_TARGET_YEAR - 1, LATEST_TARGET_YEAR]                  # 2024, 2025
FORECAST_TARGET_YEAR = LATEST_TARGET_YEAR + 1   # 2026, predicted from 2025 features
COVID_TARGET_YEARS = [2020, 2021]
VERY_HIGH_RATE_PCT = 25.0   # a youth unemployment rate above this is described as very high

# Missing-value rules of the data preparation (02_build_panel.py).
MISSING_SHARE_LIMIT_PCT = 30.0     # a feature missing for more than this share of region-years is flagged
SUMMARY_DECIMALS = 10              # decimals kept in the JSON summaries (see write_summary)
MAX_CARRY_FORWARD_YEARS = 2        # a published value fills later gaps for at most this many years
MIN_REGIONS_FOR_MEDIAN = 3         # a country-year median needs at least this many observed regions

# Temporal split of Stage 1: fit, tune, test. The test years are never used for tuning.
STAGE1_TRAIN_YEARS = list(range(2016, 2023))    # target years 2016 ... 2022
STAGE1_VALIDATION_YEAR = 2023
STAGE1_TEST_YEARS = [2024, 2025]
# Stage 2 has two target years only: fit on the first, test on the second.
STAGE2_TRAIN_YEAR, STAGE2_TEST_YEAR = STAGE2_TARGET_YEARS


# --------------------------------------------------------------------------- #
# Geography helpers
# --------------------------------------------------------------------------- #
# Codes of country groups (euro area, EU, EFTA) start with these letters; no country does.
AGGREGATE_CODE_PREFIXES = ("EA", "EU", "EF")


def classify_geo_level(geo_code: str) -> str:
    """Return the territorial level of a Eurostat geo code.

    'national' (2 characters), 'NUTS1' (3), 'NUTS2' (4), 'NUTS3' (5),
    'extra_regio' (any code whose regional part is all Z, e.g. ATZZ),
    'unknown_region' (regional part all X, e.g. FRXX: not regionalised) or
    'aggregate' (EU27_2020, EA20, EFTA and other non-NUTS codes).
    """
    code = str(geo_code)
    if not code[:2].isalpha() or not code.isalnum() or len(code) > 5 or code[:2] in AGGREGATE_CODE_PREFIXES:
        return "aggregate"
    if len(code) > 2 and set(code[2:]) == {"Z"}:
        return "extra_regio"
    if len(code) > 2 and set(code[2:]) == {"X"}:
        return "unknown_region"
    return {2: "national", 3: "NUTS1", 4: "NUTS2", 5: "NUTS3"}.get(len(code), "aggregate")


def country_of(geo_code: str) -> str:
    """First two letters of a geo code = the country code."""
    return str(geo_code)[:2]


def is_eu27_nuts2(geo_code: str) -> bool:
    """True for 4-character NUTS 2 codes of EU27 countries (no aggregates, no extra-regio)."""
    return classify_geo_level(geo_code) == "NUTS2" and country_of(geo_code) in EU27_COUNTRY_CODES


def add_geo_columns(long_table: pd.DataFrame) -> pd.DataFrame:
    """Add 'country' and 'geo_level' columns derived from the 'geo' column."""
    table = long_table.copy()
    table["country"] = table["geo"].map(country_of)
    table["geo_level"] = table["geo"].map(classify_geo_level)
    return table


# --------------------------------------------------------------------------- #
# Eurostat format helpers
# --------------------------------------------------------------------------- #
def clean_flag(raw_flag) -> str:
    """Reduce a raw Eurostat flag cell to its letters.

    The API returns '' (no flag), one or more letters ('b', 'u', 'bu', ...) or ': u',
    where ':' means the value itself is not available. The colon is dropped here because
    a missing value is already visible as NaN in the value column.

    Letters in the tables used: b break in series, u low reliability, d definition
    differs, e estimated, p provisional, m imputed by Eurostat, c or @C confidential.
    A flag WITHOUT a value (': u', ': c') means Eurostat withheld the figure.
    """
    if raw_flag is None or (isinstance(raw_flag, float) and pd.isna(raw_flag)):
        return ""
    return str(raw_flag).replace(":", "").strip()


def has_flag(flag_series: pd.Series, flag_letter: str) -> pd.Series:
    """Boolean series: does the (cleaned) flag contain this letter, e.g. 'u' or 'b'?"""
    return flag_series.fillna("").astype(str).str.contains(flag_letter, regex=False)


def melt_eurostat_wide_to_long(wide_table: pd.DataFrame) -> pd.DataFrame:
    """Melt a table from eurostat.get_data_df(flags=True) into long format.

    Input columns: the dataset's dimensions, 'geo\\TIME_PERIOD', and one
    '<period>_value' and '<period>_flag' column per period.
    Output columns: the dimensions, 'geo', 'period' (e.g. '2021' or '2021-Q3'),
    'value' (float, NaN when not available) and 'flag' (cleaned letters).
    Rows with neither a value nor a flag are dropped; rows with a flag but no
    value (suppressed, e.g. ': u') are kept so they can be counted.
    """
    geo_column = next(col for col in wide_table.columns if str(col).lower().startswith("geo"))
    value_columns = [col for col in wide_table.columns if str(col).endswith("_value")]
    flag_columns = [col for col in wide_table.columns if str(col).endswith("_flag")]
    dimension_columns = [
        col for col in wide_table.columns
        if col != geo_column and col not in value_columns and col not in flag_columns
    ]
    id_columns = dimension_columns + [geo_column]

    long_values = wide_table.melt(
        id_vars=id_columns, value_vars=value_columns, var_name="period", value_name="value"
    )
    long_values["period"] = long_values["period"].str.replace("_value", "", regex=False)

    long_flags = wide_table.melt(
        id_vars=id_columns, value_vars=flag_columns, var_name="period", value_name="flag"
    )
    long_flags["period"] = long_flags["period"].str.replace("_flag", "", regex=False)

    long_table = long_values.merge(long_flags, on=id_columns + ["period"], how="left", validate="1:1")
    long_table = long_table.rename(columns={geo_column: "geo"})
    long_table["value"] = pd.to_numeric(long_table["value"], errors="coerce")
    long_table["flag"] = long_table["flag"].map(clean_flag)
    long_table["geo"] = long_table["geo"].astype(str).str.strip()

    is_empty_cell = long_table["value"].isna() & (long_table["flag"] == "")
    return long_table.loc[~is_empty_cell].reset_index(drop=True)


def require_file(file_path: Path, written_by: str) -> Path:
    """Return 'file_path' if it exists; otherwise stop and name the script that writes it."""
    if not file_path.exists():
        raise FileNotFoundError(f"{file_path} not found. Run `python src/{written_by}` first.")
    return file_path


def read_raw_dataset(dataset_code: str) -> pd.DataFrame:
    """Read a cached raw pull (data/raw/<code>.csv) exactly as it was saved."""
    raw_path = require_file(RAW_DATA_DIR / f"{dataset_code}.csv", "01_download_eurostat.py")
    # keep_default_na=False so that text such as 'NA' is never read as missing;
    # only truly empty cells become NaN.
    return pd.read_csv(raw_path, keep_default_na=False, na_values=[""], low_memory=False)


def read_raw_dataset_long(dataset_code: str) -> pd.DataFrame:
    """Read a cached raw pull and return it in long format with geo helper columns."""
    return add_geo_columns(melt_eurostat_wide_to_long(read_raw_dataset(dataset_code)))


# --------------------------------------------------------------------------- #
# Output helpers
# --------------------------------------------------------------------------- #
TABLE_DECIMALS = 9   # far finer than any printed format, far coarser than floating-point noise


def print_section(title: str) -> None:
    """Print a visible section header in the console log."""
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def save_table(table: pd.DataFrame, file_stem: str, index: bool = False, float_format: str = "%.3f") -> None:
    """Save a table to outputs/tables/ as both CSV and Markdown (same file stem).

    Numbers are rounded to TABLE_DECIMALS decimals before they are formatted. The sum over
    the trees of a forest comes out a few 1e-15 apart from run to run (the order of the
    additions depends on the threads). Without this step a value that sits exactly on a
    rounding boundary could be printed as 12.344 in one run and 12.345 in the next, and a
    zero as 0.000 or -0.000.
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table = table.copy()
    float_columns = table.select_dtypes("float").columns
    table[float_columns] = table[float_columns].round(TABLE_DECIMALS) + 0.0   # + 0.0 turns -0.0 into 0.0
    table.to_csv(TABLES_DIR / f"{file_stem}.csv", index=index, float_format=float_format)
    markdown_text = table.to_markdown(index=index, floatfmt=float_format.replace("%", ""))
    (TABLES_DIR / f"{file_stem}.md").write_text(markdown_text + "\n", encoding="utf-8")
    print(f"  saved outputs/tables/{file_stem}.csv and .md  ({len(table)} rows)")


def require_output(file_path: Path) -> Path:
    """Return the path of an output of scripts 01-06, or stop with a message that says what to run."""
    if not file_path.exists():
        raise FileNotFoundError(f"{file_path} not found. Run scripts 01 to 06 in order first (see README.md).")
    return file_path


def read_table(file_stem: str) -> pd.DataFrame:
    """One of the CSV tables in outputs/tables/."""
    return pd.read_csv(require_output(TABLES_DIR / f"{file_stem}.csv"))


def read_summary(file_stem: str) -> dict:
    """One of the JSON summaries in outputs/tables/ (panel, descriptives, stage1, stage2)."""
    return json.loads(require_output(TABLES_DIR / f"{file_stem}.json").read_text(encoding="utf-8"))


def rounded_floats(value, decimals: int = SUMMARY_DECIMALS):
    """A copy of a nested dictionary or list in which every decimal number is rounded."""
    if isinstance(value, float):
        return round(float(value), decimals)
    if isinstance(value, dict):
        return {key: rounded_floats(item, decimals) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded_floats(item, decimals) for item in value]
    return value


def write_summary(file_stem: str, summary: dict) -> Path:
    """Save a JSON summary in outputs/tables/ and return its path.

    Decimal numbers are rounded to SUMMARY_DECIMALS places. A forest adds up its trees in
    parallel, so the last digits of an error (the 15th or 16th) differ from run to run;
    without the rounding the file would change on every run although no result has changed.
    """
    summary_path = TABLES_DIR / f"{file_stem}.json"
    summary_path.write_text(json.dumps(rounded_floats(summary), indent=2), encoding="utf-8")
    return summary_path


def model_table_codes(data_dictionary: pd.DataFrame) -> set:
    """Codes of the Eurostat tables behind the target and the predictors, read from the data dictionary."""
    in_models = data_dictionary[data_dictionary["role"].str.startswith(("target", "predictor"))]
    codes = set()
    for source in in_models["source_code"].dropna():
        codes.update(code for code in str(source).replace("(", " ").replace(")", " ").replace(",", " ")
                     .replace("/", " ").replace(":", " ").split() if "_" in code)
    return codes


def model_tables_used(data_dictionary: pd.DataFrame) -> int:
    """Number of Eurostat tables behind the target and the predictors."""
    return len(model_table_codes(data_dictionary))


def as_markdown(table: pd.DataFrame, digits: int = 2) -> str:
    """A table as Markdown text, numbers with 'digits' decimals."""
    return table.to_markdown(index=False, floatfmt=f".{digits}f")


# --------------------------------------------------------------------------- #
# NUTS version harmonisation
# --------------------------------------------------------------------------- #
# The pipeline works on the NUTS 2024 classification (244 EU27 NUTS 2 regions).
# Several Eurostat tables still carry codes of earlier NUTS versions for some
# years. The two dictionaries below come from Eurostat's correspondence tables
# (NUTS 2013-2016, 2016-2021 and 2021-2024, sheet "Changes NUTS-2") and were
# checked against the GISCO boundary files of each version.

# (1) Same region under a new code. The old code's values are relabelled for
#     every variable, including the target. NL31/NL33 are "boundary shifts" in
#     the 2021-2024 correspondence: one municipality (Vijfheerenlanden) moved
#     from Zuid-Holland to Utrecht. The regions are treated as the same, so
#     values published under the old codes refer to the slightly different old
#     boundaries.
NUTS_RECODES = {
    "NL31": "NL35",   # Utrecht (NUTS 2021 -> 2024, boundary shift)
    "NL33": "NL36",   # Zuid-Holland (NUTS 2021 -> 2024, boundary shift)
    "PL11": "PL71",   # Lodzkie (NUTS 2013 -> 2016, recode)
    "PL31": "PL81",   # Lubelskie
    "PL32": "PL82",   # Podkarpackie
    "PL33": "PL72",   # Swietokrzyskie
    "PL34": "PL84",   # Podlaskie
}

# (2) Region that was split or substantially reshaped: new code -> the old
#     region it (mostly) came from. A new region has no own series before the
#     change, so FEATURES inherit the old region's value for those years and
#     the cell is flagged 'predecessor' in the granularity column. The TARGET
#     is never inherited: a new region enters the panel only with its own
#     published unemployment rate.
NUTS_PREDECESSORS = {
    "PT19": "PT16",   # Centro: lost Oeste and Medio Tejo to PT1D (NUTS 2024)
    "PT1D": "PT16",   # Oeste e Vale do Tejo: new, 53% of its area from old Centro, rest from old Alentejo
    "PT1A": "PT17",   # Grande Lisboa: split of Area Metropolitana de Lisboa
    "PT1B": "PT17",   # Peninsula de Setubal: split of Area Metropolitana de Lisboa
    "PT1C": "PT18",   # Alentejo: lost Leziria do Tejo to PT1D
    "HR02": "HR04",   # Panonska Hrvatska: split of Kontinentalna Hrvatska (NUTS 2021)
    "HR05": "HR04",   # Grad Zagreb
    "HR06": "HR04",   # Sjeverna Hrvatska
    "HU11": "HU10",   # Budapest: split of Kozep-Magyarorszag (NUTS 2016)
    "HU12": "HU10",   # Pest
    "LT01": "LT00",   # Sostines regionas: split of Lithuania (NUTS 2016)
    "LT02": "LT00",   # Vidurio ir vakaru Lietuvos regionas
    "IE04": "IE01",   # Northern and Western: from Border, Midland and Western (NUTS 2016)
    "IE05": "IE02",   # Southern: from Southern and Eastern
    "IE06": "IE02",   # Eastern and Midland: Dublin and Mid-East (about 80% of its population) came from IE02
    "PL91": "PL12",   # Warszawski stoleczny: split of Mazowieckie (NUTS 2016)
    "PL92": "PL12",   # Mazowiecki regionalny
}

# (3) NUTS 1 units that no longer exist. Poland regrouped its regions in NUTS 2016:
#     the former PL1 (Lodzkie, Mazowieckie) and PL3 (Lubelskie, Podkarpackie,
#     Swietokrzyskie, Podlaskie) became PL7, PL8 and PL9. Tables that publish
#     Polish figures at NUTS 1 still use the old units for the years before the
#     change, so the granularity fill also looks a region up under its former unit.
FORMER_NUTS1_OF_REGION = {
    "PL71": "PL1", "PL91": "PL1", "PL92": "PL1",
    "PL72": "PL3", "PL81": "PL3", "PL82": "PL3", "PL84": "PL3",
}

# Codes for "region unknown / not regionalised" that some tables carry.
NUTS_UNKNOWN_REGION_CODES = {"FRXX", "HUXX"}
# Countries whose regions changed in the latest revision (NUTS 2021 -> NUTS 2024).
NUTS_2021_TO_2024_COUNTRIES = ("NL", "PT")


def apply_nuts_recodes(long_table: pd.DataFrame, label: str = "") -> pd.DataFrame:
    """Relabel old codes of unchanged regions (NUTS_RECODES) in a long table.

    If a value exists for the same year under both the old and the new code,
    the one published under the current code is kept. With a 'label', the number of
    such cases and the largest difference between the two values are printed.
    """
    table = long_table.copy()
    table["published_under_old_code"] = table["geo"].isin(NUTS_RECODES)
    table["geo"] = table["geo"].replace(NUTS_RECODES)
    key_columns = [col for col in table.columns if col not in {"value", "flag", "published_under_old_code"}]
    published_twice = table.dropna(subset=["value"]).groupby(key_columns)["value"].agg(["size", "min", "max"])
    published_twice = published_twice[published_twice["size"] > 1]
    if label and len(published_twice):
        largest_gap_pct = 100 * ((published_twice["max"] - published_twice["min"]) / published_twice["max"].abs()).max()
        print(f"  {label}: {len(published_twice)} values are published under both the old and the current code of a "
              f"relabelled region (largest difference {largest_gap_pct:.1f}%); the current code's value is kept")
    # Current-code rows with a value first, so drop_duplicates keeps them.
    table["sort_missing"] = table["value"].isna()
    table = table.sort_values(["sort_missing", "published_under_old_code"]).drop_duplicates(key_columns, keep="first")
    return table.drop(columns="sort_missing").sort_values(key_columns).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Column names of the modelling panels (written by 02_build_panel.py)
# --------------------------------------------------------------------------- #
TARGET_COLUMN = "youth_unemp_rate_15_29"
LAGGED_TARGET_COLUMN = "youth_unemp_rate_15_29_lag1"
ROBUSTNESS_TARGET_COLUMN = "robustness_target_youth_unemp_rate_15_24"
ROBUSTNESS_LAGGED_TARGET_COLUMN = "youth_unemp_rate_15_24_lag1"

DIGITAL_FEATURES = [
    "hh_internet_access_lag1", "internet_daily_use_lag1", "internet_use_last_3m_lag1",
    "internet_banking_lag1", "social_network_use_lag1", "online_purchase_12m_lag1",
]
ECONOMIC_FEATURES = [
    "log_gdp_pps_per_inhabitant_lag1", "employment_rate_20_64_lag1", "unemp_rate_15_74_lag1",
    "emp_share_info_comm_lag1", "emp_share_industry_lag1", "emp_share_high_tech_lag1",
    "emp_share_knowledge_services_lag1", "rd_expenditure_pct_gdp_lag1",
]
DEMOGRAPHIC_FEATURES = [
    "youth_population_share_lag1", "log_population_total_lag1", "log_population_density_lag1",
]
EDUCATION_FEATURES = [
    "tertiary_attainment_25_64_lag1", "tertiary_attainment_25_34_lag1",
    "early_leavers_18_24_lag1", "adult_learning_25_64_lag1",
]
# The 21 numeric lag-1 predictors of the structural specification (Stage 1).
STRUCTURAL_FEATURES = DIGITAL_FEATURES + ECONOMIC_FEATURES + DEMOGRAPHIC_FEATURES + EDUCATION_FEATURES
# Stage 2 adds enterprise AI adoption and digital labour demand.
STAGE2_EXTRA_FEATURES = ["ai_ent_share_lag1", "oja_ict_specialist_share_lag1"]
AI_GRANULARITY_COLUMN = "ai_granularity_lag1"

FEATURE_GROUP = {
    **{feature: "digital" for feature in DIGITAL_FEATURES},
    **{feature: "economic" for feature in ECONOMIC_FEATURES},
    **{feature: "demographic" for feature in DEMOGRAPHIC_FEATURES},
    **{feature: "education" for feature in EDUCATION_FEATURES},
    **{feature: "AI and labour demand" for feature in STAGE2_EXTRA_FEATURES},
}

# Readable labels for tables and figures.
FEATURE_LABELS = {
    TARGET_COLUMN: "Youth unemployment rate 15-29",
    LAGGED_TARGET_COLUMN: "Youth unemployment rate 15-29 (t-1)",
    ROBUSTNESS_TARGET_COLUMN: "Youth unemployment rate 15-24",
    "hh_internet_access_lag1": "Households with internet access",
    "internet_daily_use_lag1": "Daily internet users",
    "internet_use_last_3m_lag1": "Internet users, last 3 months",
    "internet_banking_lag1": "Internet banking users",
    "social_network_use_lag1": "Social network users",
    "online_purchase_12m_lag1": "Online shoppers, last 12 months",
    "log_gdp_pps_per_inhabitant_lag1": "GDP per inhabitant (log PPS)",
    "employment_rate_20_64_lag1": "Employment rate 20-64",
    "unemp_rate_15_74_lag1": "Total unemployment rate 15-74",
    "emp_share_info_comm_lag1": "Employment share: information and communication",
    "emp_share_industry_lag1": "Employment share: industry",
    "emp_share_high_tech_lag1": "Employment share: high-tech sectors",
    "emp_share_knowledge_services_lag1": "Employment share: knowledge-intensive services",
    "rd_expenditure_pct_gdp_lag1": "R&D expenditure (% of GDP)",
    "youth_population_share_lag1": "Population share aged 15-29",
    "log_population_total_lag1": "Population (log)",
    "log_population_density_lag1": "Population density (log)",
    "tertiary_attainment_25_64_lag1": "Tertiary attainment 25-64",
    "tertiary_attainment_25_34_lag1": "Tertiary attainment 25-34",
    "early_leavers_18_24_lag1": "Early leavers from education 18-24",
    "adult_learning_25_64_lag1": "Adult learning participation 25-64",
    "ai_ent_share_lag1": "Enterprises using AI",
    "oja_ict_specialist_share_lag1": "ICT-specialist share of online job ads",
    AI_GRANULARITY_COLUMN: "Territorial level of the AI adoption figure",
    "year": "Year",
    "covid_flag": "COVID year (2020-2021)",
    "country": "Country",
}


def feature_label(column: str) -> str:
    """Readable label of a panel column (falls back to the column name)."""
    return FEATURE_LABELS.get(column, column)


def in_sentence(label: str) -> str:
    """Lower-case the first letter of a label for use inside a sentence.

    A label that starts with an acronym (LASSO, ICT-specialist share, R&D ...) is returned
    unchanged, so 'LASSO' never becomes 'lASSO'.
    """
    first_word = label.split()[0]
    starts_with_acronym = sum(character.isupper() for character in first_word) > 1
    return label if starts_with_acronym else label[0].lower() + label[1:]


def format_parameters(parameters: dict) -> str:
    """'max_depth 3, min_samples_leaf 5' from a dictionary of tuned hyperparameters."""
    return ", ".join(f"{name} {value}" for name, value in parameters.items()) if parameters else "none"


def join_names(names: list[str]) -> str:
    """'A, B and C' from a list of names."""
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# Three country groups for colouring scatter plots. 27 countries cannot be told
# apart by colour, so colour shows the group and a text label names the country.
COUNTRY_GROUPS = {
    "Southern Europe": ["CY", "EL", "ES", "IT", "MT", "PT"],
    "Central and Eastern Europe": ["BG", "CZ", "EE", "HR", "HU", "LT", "LV", "PL", "RO", "SI", "SK"],
    "Northern and Western Europe": ["AT", "BE", "DE", "DK", "FI", "FR", "IE", "LU", "NL", "SE"],
}
COUNTRY_GROUP_OF = {country: group for group, countries in COUNTRY_GROUPS.items() for country in countries}


# --------------------------------------------------------------------------- #
# Figure style: one look for every figure in the report and the deck
# --------------------------------------------------------------------------- #
# Colour roles. Categorical colours are used in this fixed order; the first three
# stay distinguishable for colour-blind readers in scatter plots and maps.
COLOR_BLUE, COLOR_ORANGE, COLOR_AQUA = "#2a78d6", "#eb6834", "#1baf7a"
COLOR_TEXT, COLOR_TEXT_MUTED = "#0b0b0b", "#52514e"
COLOR_GRID, COLOR_NO_DATA = "#e6e5e1", "#c4c3bc"
COUNTRY_GROUP_COLORS = {
    "Southern Europe": COLOR_ORANGE,
    "Central and Eastern Europe": COLOR_AQUA,
    "Northern and Western Europe": COLOR_BLUE,
}
# Sequential scale (one hue, light to dark) for magnitudes such as unemployment rates.
SEQUENTIAL_BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
# Diverging scale (blue - neutral grey - red) for signed values such as residuals.
DIVERGING_BLUE_RED = ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f3aaa6", "#e0605e", "#a82424"]
# On maps the neutral class is a slightly darker grey, so that EU regions in that class
# stay visible next to the white neighbouring countries.
DIVERGING_BLUE_RED_MAP = DIVERGING_BLUE_RED[:3] + ["#dddcd6"] + DIVERGING_BLUE_RED[4:]

# Class limits (in %) of every map of the youth unemployment rate, observed or predicted,
# so that the maps can be compared with each other.
YOUTH_UNEMPLOYMENT_MAP_BREAKS = [5, 7.5, 10, 15, 20, 30]

# Regions the main map frame cannot show: eight outermost regions lie outside it and the two
# Spanish cities on the African coast are too small to see. Each is drawn in an inset.
MAP_INSET_REGIONS = {
    "ES70": "Canarias", "ES63": "Ceuta", "ES64": "Melilla", "PT20": "Açores", "PT30": "Madeira",
    "FRY1": "Guadeloupe", "FRY2": "Martinique", "FRY3": "Guyane", "FRY4": "La Réunion", "FRY5": "Mayotte",
}
# An inset is framed on the parts of a region that have at least this share of the area of
# its largest part.
INSET_MAIN_PART_SHARE = 0.2
# Neighbouring territories left out of the map background because they lie under the legend.
MAP_BACKGROUND_EXCLUDED_COUNTRIES = ["IS"]
MAP_BACKGROUND_EXCLUDED_REGIONS = ["NO0B"]          # Svalbard and Jan Mayen

# Acknowledgements the data providers ask for; printed under every figure.
SOURCE_NOTE = "Source: own calculations based on Eurostat data."
SOURCE_NOTE_MAP = SOURCE_NOTE + " Administrative boundaries: © EuroGeographics."
# Sentence for the caption of every map.
MAP_INSET_NOTE = (f"The {len(MAP_INSET_REGIONS)} boxes under the map show the outermost regions and the cities of "
                  "Ceuta and Melilla, each at its own scale.")


def apply_plot_style() -> None:
    """Set matplotlib defaults shared by all figures (call once per script)."""
    import matplotlib

    matplotlib.use("Agg")   # write files, never open a window
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 300, "figure.facecolor": "white", "axes.facecolor": "white",
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 9.5, "axes.labelcolor": COLOR_TEXT_MUTED, "text.color": COLOR_TEXT,
        "axes.edgecolor": "#b9b8b2", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": COLOR_GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": COLOR_TEXT_MUTED, "ytick.color": COLOR_TEXT_MUTED, "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5, "legend.frameon": False, "legend.fontsize": 8.5,
    })


def save_figure(figure, file_stem: str, source_note: str = SOURCE_NOTE) -> None:
    """Save a figure to outputs/figures/<file_stem>.png at 300 dpi and close it.

    The source note is written under the lowest element of the figure, wherever the
    layout has put it, so it never overlaps an axis label.
    """
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    if source_note:
        drawn_area = figure.get_tightbbox(figure.canvas.get_renderer())      # in inches
        figure.text(drawn_area.x0 / figure.get_figwidth(), drawn_area.y0 / figure.get_figheight() - 0.012,
                    source_note, ha="left", va="top", fontsize=7, color=COLOR_TEXT_MUTED)
    figure.savefig(FIGURES_DIR / f"{file_stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"  saved outputs/figures/{file_stem}.png")


def write_caption(file_stem: str, title: str, paragraph: str) -> None:
    """Add or replace the caption of one figure in outputs/figures/captions.md.

    The file holds one '## <file_stem>' section per figure, sorted by figure number,
    so each script can update its own captions without touching the others.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    captions_path = FIGURES_DIR / "captions.md"
    header = ("# Figure captions\n\nOne paragraph of interpretation per figure, generated by the scripts in "
              "`src/` from the data (re-running a script rewrites its captions).\n")
    sections = {}
    if captions_path.exists():
        for block in captions_path.read_text(encoding="utf-8").split("\n## ")[1:]:
            stem, _, body = block.partition("\n")
            sections[stem.strip()] = body.strip()
    sections[file_stem] = f"**{title}**\n\n{' '.join(paragraph.split())}"
    body_text = "".join(f"\n## {stem}\n\n{sections[stem]}\n" for stem in sorted(sections))
    captions_path.write_text(header + body_text, encoding="utf-8")


def load_nuts2_boundaries():
    """EU27 and neighbouring NUTS 2 boundaries (GISCO NUTS 2024) in the ETRS89-LAEA projection."""
    import geopandas as gpd

    boundary_path = require_file(RAW_DATA_DIR / "NUTS_RG_20M_2024_4326_LEVL_2.geojson", "02_build_panel.py")
    boundaries = gpd.read_file(boundary_path)[["NUTS_ID", "CNTR_CODE", "geometry"]].to_crs(epsg=3035)
    return boundaries.rename(columns={"NUTS_ID": "geo", "CNTR_CODE": "country"})


def plot_nuts2_choropleth(axis, values: pd.Series, class_breaks: list[float], class_colors: list[str],
                          legend_title: str, class_labels: list[str] | None = None,
                          no_data_label: str = "no published value") -> None:
    """Draw a classed NUTS 2 map of the EU27 on a matplotlib axis.

    values        Series indexed by NUTS 2 code
    class_breaks  upper bounds of all classes except the last, e.g. [5, 10, 15] gives 4 classes
    class_colors  one colour per class (len(class_breaks) + 1)
    The frame shows continental Europe. The regions in MAP_INSET_REGIONS (outermost regions,
    Ceuta and Melilla) are drawn in a row of insets under the map, each at its own scale.
    """
    import numpy as np
    from matplotlib.patches import Patch

    boundaries = load_nuts2_boundaries()
    eu27 = boundaries[boundaries["geo"].map(is_eu27_nuts2)].copy()
    # Neighbouring countries are drawn as context: white with a thin outline, so they
    # cannot be mistaken for a data class.
    neighbours = boundaries[~boundaries["country"].isin(EU27_COUNTRY_CODES + MAP_BACKGROUND_EXCLUDED_COUNTRIES)
                            & ~boundaries["geo"].isin(MAP_BACKGROUND_EXCLUDED_REGIONS)]
    neighbours.plot(ax=axis, color="white", edgecolor="#c9c8c2", linewidth=0.35)

    eu27["value"] = eu27["geo"].map(values)
    has_value = eu27["value"].notna()
    eu27["fill_color"] = COLOR_NO_DATA
    eu27.loc[has_value, "fill_color"] = [
        class_colors[class_index] for class_index in np.digitize(eu27.loc[has_value, "value"], class_breaks, right=True)]
    if (~has_value).any():
        eu27[~has_value].plot(ax=axis, color=COLOR_NO_DATA, edgecolor="white", linewidth=0.3, hatch="////")
    eu27[has_value].plot(ax=axis, color=eu27.loc[has_value, "fill_color"], edgecolor="white", linewidth=0.3)

    if class_labels is None:
        class_labels = ([f"up to {class_breaks[0]:g}"]
                        + [f"{low:g} to {high:g}" for low, high in zip(class_breaks[:-1], class_breaks[1:])]
                        + [f"above {class_breaks[-1]:g}"])
    legend_handles = [Patch(facecolor=color, edgecolor="white", label=label)
                      for color, label in zip(class_colors, class_labels)]
    if (~has_value).any():
        legend_handles.append(Patch(facecolor=COLOR_NO_DATA, edgecolor="white", hatch="////", label=no_data_label))
    axis.legend(handles=legend_handles, title=legend_title, loc="upper left", fontsize=8,
                title_fontsize=8.5, alignment="left", borderaxespad=0.2)
    axis.set_xlim(2.45e6, 6.65e6)
    axis.set_ylim(1.30e6, 5.45e6)
    axis.set_axis_off()
    _draw_region_insets(axis, eu27)


def _draw_region_insets(axis, eu27) -> None:
    """Row of small boxes under the map, one per region in MAP_INSET_REGIONS.

    Each box shows one region in its map colour, in longitude and latitude at the region's
    own scale (the boxes are not comparable in size with the map or with each other).
    """
    import numpy as np

    inset_regions = eu27[eu27["geo"].isin(MAP_INSET_REGIONS)].to_crs(epsg=4326).set_index("geo")
    box_width, box_height, box_gap = 0.086, 0.086, 0.0156
    for position, (code, label) in enumerate(MAP_INSET_REGIONS.items()):
        if code not in inset_regions.index:
            continue
        region = inset_regions.loc[[code]]
        inset = axis.inset_axes([position * (box_width + box_gap), -0.115, box_width, box_height])
        has_value = bool(region["value"].notna().iloc[0])
        region.plot(ax=inset, color=region["fill_color"].iloc[0], edgecolor="#7d7c77", linewidth=0.3,
                    hatch=None if has_value else "////")
        # Zoom on the main islands: small islets far from them (Saint-Martin for Guadeloupe, the
        # Selvagens for Madeira) would otherwise shrink the region to a few dots.
        parts = region.explode(index_parts=False)
        part_areas = parts.to_crs(epsg=3035).area.to_numpy()
        main_parts = parts[part_areas >= INSET_MAIN_PART_SHARE * part_areas.max()]
        west, south, east, north = main_parts.total_bounds
        margin_x, margin_y = 0.12 * (east - west), 0.12 * (north - south)
        inset.set_xlim(west - margin_x, east + margin_x)
        inset.set_ylim(south - margin_y, north + margin_y)
        # One degree of longitude is shorter than one of latitude away from the equator.
        inset.set_aspect(1 / np.cos(np.radians((south + north) / 2)), adjustable="datalim")
        inset.set_xticks([])
        inset.set_yticks([])
        inset.grid(False)
        for spine in inset.spines.values():
            spine.set_visible(True)
            spine.set_color("#b9b8b2")
            spine.set_linewidth(0.6)
        inset.set_xlabel(label, fontsize=7, labelpad=2, color=COLOR_TEXT)
