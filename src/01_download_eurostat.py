"""Step 1: download every Eurostat dataset used in the project and cache it.

Reads
    Eurostat dissemination API (through the `eurostat` Python package). No local input.

Writes
    data/raw/<dataset_code>.csv   one file per dataset, exactly as returned by
                                  eurostat.get_data_df(flags=True): one row per series,
                                  one '<period>_value' and '<period>_flag' column per period
    data/raw/pull_log.csv         one line appended per download (code, pull date, rows,
                                  observations, years covered, geo codes count, Eurostat's
                                  last update of the dataset, filters)
    outputs/tables/tab_01_download_summary.(csv|md)                what came back, with filters and links
    outputs/tables/tab_02_ict_ai_granularity_by_country.(csv|md)   territorial level per country

How it works, for every dataset in DATASET_PULLS:
    1. print the dataset's dimensions and, for each dimension we filter on, every
       code that exists in the dataset with its label (codes are inspected, never guessed);
    2. check that every code we ask for exists; stop with a clear error if not;
    3. pull the filtered data with flags and check what came back: exactly the requested
       codes, no duplicate series, numeric values; then save it and log the pull.

Caching: a dataset that is already in data/raw/ is NOT downloaded again, so the
analysis stays on one data vintage and a re-run needs no network connection.
`--refresh` re-downloads every table and overwrites the cached files; add
`--only <code> [<code> ...]` to limit a run, or a refresh, to the tables named (without
`--refresh`, a table that is already cached is still not downloaded). The two summary
tables are always rebuilt from the cached files and the pull log.

If a pull fails the script stops and reports the dataset code. It never substitutes,
simulates or fills in values.

Run from the repository root:  python src/01_download_eurostat.py
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime

import eurostat
import pandas as pd

from utils import (
    EU27_COUNTRY_CODES,
    FIRST_FEATURE_YEAR,
    FIRST_PULL_YEAR,
    PULL_LOG_PATH,
    RAW_DATA_DIR,
    add_geo_columns,
    is_eu27_nuts2,
    melt_eurostat_wide_to_long,
    print_section,
    read_raw_dataset,
    save_table,
)

# --------------------------------------------------------------------------- #
# What to pull. One entry per Eurostat dataset code used in the project.
# 'filters' lists, per dimension, the codes we keep. Dimensions that are not
# listed have a single code in the dataset (checked at run time) or are 'geo',
# which is never filtered here: national and NUTS 1 rows are needed later for
# the granularity fill.
# --------------------------------------------------------------------------- #
DATASET_PULLS = [
    # ---- Target -------------------------------------------------------------
    {
        "code": "lfst_r_lfu3rt",
        "group": "target",
        "content": "Unemployment rate by age (15-29 target, 15-24 robustness, 15-74 lagged feature)",
        "filters": {"sex": ["T"], "isced11": ["TOTAL"], "age": ["Y15-29", "Y15-24", "Y15-74"]},
    },
    # ---- Digital adoption, households and individuals -------------------------
    {
        "code": "isoc_r_iacc_h",
        "group": "digital (ICT survey)",
        "content": "Households with internet access at home, % of households",
        "filters": {},
    },
    {
        "code": "isoc_r_broad_h",
        "group": "digital (ICT survey)",
        "content": "Households with broadband access, % of households",
        "filters": {"unit": ["PC_HH"]},
    },
    {
        "code": "isoc_r_iuse_i",
        "group": "digital (ICT survey)",
        "content": "Individuals: daily internet use, use in last 3 months, internet banking, social networks",
        "filters": {"indic_is": ["I_IDAY", "I_IU3", "I_IUBK", "I_IUSNET"], "unit": ["PC_IND"]},
    },
    {
        "code": "isoc_r_blt12_i",
        "group": "digital (ICT survey)",
        "content": "Individuals who ordered goods or services online in the last 12 months",
        "filters": {"indic_is": ["I_BLT12"], "unit": ["PC_IND"]},
    },
    {
        "code": "isoc_r_gov_i",
        "group": "digital (ICT survey)",
        # The headline indicator changed definition in 2022 (I_IUGOV12 until 2021,
        # I_IUGOV1 from 2022). I_IGOV12RT (submitting completed forms) was pulled as a
        # possible bridge between the two; it also ends in 2021 and is not used.
        "content": "Individuals interacting online with public authorities (old and new definition)",
        "filters": {"indic_is": ["I_IUGOV12", "I_IUGOV1", "I_IGOV12RT"], "unit": ["PC_IND"]},
    },
    {
        "code": "isoc_r_cux_i",
        "group": "digital (ICT survey)",
        # Pulled only to document what the table holds: the catalogue title is
        # "Individuals who have never used a computer (2006-2017)". It has no
        # indic_is dimension, so there is no online job-search indicator in it.
        "content": "Individuals who have never used a computer (discontinued 2017; no job-search indicator)",
        "filters": {},
    },
    # ---- AI adoption and digital labour demand (Stage 2) ----------------------
    {
        "code": "isoc_r_eb_ain2",
        "group": "AI and labour demand",
        "content": "Enterprises (10+ employees) using at least one AI technology, regional",
        "filters": {
            "nace_r2": ["C10-S951_X_K"], "size_emp": ["GE10"],
            "indic_is": ["E_AI_TANY"], "unit": ["PC_ENT"],
        },
    },
    {
        "code": "isoc_eb_ai",
        "group": "AI and labour demand",
        "content": "Enterprises (10+ employees) using at least one AI technology, national",
        "filters": {
            "size_emp": ["GE10"], "nace_r2": ["C10-S951_X_K"],
            "indic_is": ["E_AI_TANY"], "unit": ["PC_ENT"],
        },
    },
    {
        "code": "isoc_sk_oja1",
        "group": "AI and labour demand",
        "content": "Share of online job ads for ICT specialists in all online job ads (quarterly, experimental)",
        "filters": {},
        "all_periods": True,   # quarterly series starts 2019-Q4; keep every quarter
    },
    # ---- Economic and demographic indicators --------------------------------
    {
        "code": "nama_10r_2gdp",
        "group": "economic",
        "content": "GDP per inhabitant in purchasing power standards (PPS, EU27 from 2020)",
        "filters": {"unit": ["PPS_EU27_2020_HAB"]},
    },
    {
        "code": "nama_10r_2hhinc",
        "group": "economic",
        "content": "Net disposable income of households per inhabitant, PPS (optional feature)",
        "filters": {"unit": ["PPS_EU27_2020_HAB"], "direct": ["BAL"], "na_item": ["B6N"]},
    },
    {
        "code": "lfst_r_lfe2emprt",
        "group": "economic",
        "content": "Employment rate, age 20-64",
        "filters": {"sex": ["T"], "age": ["Y20-64"]},
    },
    {
        "code": "lfst_r_lfe2en2",
        "group": "economic",
        "content": "Employment by NACE section: total, J (information and communication), B-E (industry)",
        "filters": {"nace_r2": ["TOTAL", "J", "B-E"], "age": ["Y15-64"], "sex": ["T"]},
    },
    {
        "code": "htec_emp_reg2",
        "group": "economic",
        "content": "Employment in high-technology sectors and knowledge-intensive services, % of employment",
        "filters": {"nace_r2": ["HTC", "KIS"], "unit": ["PC_EMP"], "sex": ["T"]},
    },
    {
        "code": "rd_e_gerdreg",
        "group": "economic",
        "content": "R&D expenditure (GERD), all sectors, % of GDP",
        "filters": {"sectperf": ["TOTAL"], "unit": ["PC_GDP"]},
    },
    {
        "code": "demo_r_pjangrp3",
        "group": "demographic",
        # demo_r_pjangrp3 is used instead of demo_r_d2jan because it already has
        # five-year age groups, so 15-29 is the sum of three rows.
        "content": "Population on 1 January: total and ages 15-19, 20-24, 25-29",
        "filters": {"sex": ["T"], "age": ["TOTAL", "Y15-19", "Y20-24", "Y25-29"]},
    },
    {
        "code": "demo_r_d3dens",
        "group": "demographic",
        "content": "Population density, persons per km2 (table includes NUTS 2 rows)",
        "filters": {},
    },
    {
        "code": "reg_area3",
        "group": "demographic",
        # Needed only where demo_r_d3dens has no NUTS 2 value (every region in the latest
        # year, a few new regions in all years): density is then population / land area.
        "content": "Land area in km2 (to compute population density where it is not published)",
        "filters": {"landuse": ["L0008"], "unit": ["KM2"]},
    },
    # ---- Education indicators -----------------------------------------------
    {
        "code": "edat_lfse_04",
        "group": "education",
        "content": "Tertiary attainment (ISCED 5-8), age 25-64 and 25-34",
        "filters": {"sex": ["T"], "isced11": ["ED5-8"], "age": ["Y25-64", "Y25-34"]},
    },
    {
        "code": "edat_lfse_16",
        "group": "education",
        "content": "Early leavers from education and training, age 18-24",
        "filters": {"sex": ["T"]},
    },
    {
        "code": "trng_lfse_04",
        "group": "education",
        "content": "Participation in education and training in the last 4 weeks, age 25-64",
        "filters": {"sex": ["T"], "age": ["Y25-64"]},
    },
    {
        "code": "edat_lfse_22",
        "group": "education",
        "content": "NEET rate 15-29 (descriptive use only, never a predictor)",
        "filters": {"sex": ["T"], "age": ["Y15-29"]},
    },
]

# Tables whose territorial detail differs by country (reported in tab_02).
GRANULARITY_REPORT_CODES = [
    "isoc_r_iacc_h", "isoc_r_broad_h", "isoc_r_iuse_i", "isoc_r_blt12_i", "isoc_r_gov_i",
    "isoc_r_eb_ain2", "isoc_sk_oja1",
]

MAX_PULL_ATTEMPTS = 3
SECONDS_BETWEEN_REQUESTS = 1.0   # be polite to the public API
SECONDS_BEFORE_RETRY = 5         # multiplied by the attempt number
DATA_BROWSER_URL = "https://ec.europa.eu/eurostat/databrowser/view/{code}/default/table?lang=en"


# --------------------------------------------------------------------------- #
# Step 1 and 2: inspect dimensions and validate the requested codes
# --------------------------------------------------------------------------- #
def inspect_and_validate(dataset: dict) -> None:
    """Print the dimensions of a dataset and the available codes of filtered dimensions.

    Raises ValueError if a requested code does not exist in the dataset, or if an
    unfiltered dimension (other than geo) has more than one code, because that
    would silently mix several series into one indicator.
    """
    code = dataset["code"]
    dimension_names = eurostat.get_pars(code)
    print(f"dimensions: {dimension_names}")

    for dimension in dimension_names:
        if dimension == "geo":
            continue
        available_codes = eurostat.get_par_values(code, dimension)
        requested_codes = dataset["filters"].get(dimension)

        if requested_codes is None:
            if len(available_codes) > 1:
                raise ValueError(
                    f"{code}: dimension '{dimension}' has {len(available_codes)} codes "
                    f"{available_codes} but no filter was set."
                )
            print(f"  {dimension}: single code {available_codes} (no filter needed)")
            continue

        code_labels = eurostat.get_dic(code, dimension, frmt="dict")
        print(f"  {dimension}: {len(available_codes)} codes available, we keep {requested_codes}")
        for available_code in available_codes:
            marker = "->" if available_code in requested_codes else "  "
            print(f"     {marker} {available_code:20s} {code_labels.get(available_code, '')}")

        unknown_codes = [c for c in requested_codes if c not in available_codes]
        if unknown_codes:
            raise ValueError(f"{code}: codes {unknown_codes} do not exist in dimension '{dimension}'.")


# --------------------------------------------------------------------------- #
# Step 3: pull, save, log
# --------------------------------------------------------------------------- #
def pull_dataset(dataset: dict) -> pd.DataFrame:
    """Download one filtered dataset with flags. Retries on network errors, then stops."""
    code = dataset["code"]
    filter_parameters = dict(dataset["filters"])
    if not dataset.get("all_periods", False):
        filter_parameters["startPeriod"] = FIRST_PULL_YEAR

    last_error = None
    for attempt in range(1, MAX_PULL_ATTEMPTS + 1):
        try:
            wide_table = eurostat.get_data_df(code, flags=True, filter_pars=filter_parameters)
            if wide_table is None or wide_table.empty:
                raise RuntimeError("the API returned no rows for these filters")
            return wide_table
        except Exception as error:  # noqa: BLE001 - report any failure with the dataset code
            last_error = error
            print(f"  attempt {attempt}/{MAX_PULL_ATTEMPTS} failed: {type(error).__name__}: {error}")
            if attempt < MAX_PULL_ATTEMPTS:
                time.sleep(SECONDS_BEFORE_RETRY * attempt)

    # Never continue with missing or invented data.
    raise RuntimeError(
        f"PULL FAILED for dataset '{code}' after {MAX_PULL_ATTEMPTS} attempts. "
        f"Last error: {type(last_error).__name__}: {last_error}"
    )


def series_key_columns(wide_table: pd.DataFrame) -> list[str]:
    """Columns that identify one series of a raw table: its dimensions and the geo code."""
    return [column for column in wide_table.columns if not str(column).endswith(("_value", "_flag"))]


def check_returned_codes(dataset: dict, wide_table: pd.DataFrame) -> None:
    """Stop if a filtered dimension of the returned table does not hold exactly the requested codes.

    A code that exists in the dataset but has no rows for our other filters would otherwise
    go unnoticed until an indicator turns out empty.
    """
    for dimension, requested_codes in dataset["filters"].items():
        returned_codes = set(wide_table[dimension].astype(str).unique())
        if returned_codes != set(requested_codes):
            raise RuntimeError(f"{dataset['code']}: dimension '{dimension}' returned {sorted(returned_codes)}, "
                               f"requested {sorted(requested_codes)}.")


def describe_pull(code: str, wide_table: pd.DataFrame) -> dict:
    """Numbers for the pull log and the summary table, computed from the raw table.

    Includes the data checks done straight after import: duplicate series (exact match on
    the key columns) and the range of the values.
    """
    long_table = add_geo_columns(melt_eurostat_wide_to_long(wide_table))
    observed = long_table.dropna(subset=["value"])
    periods_with_data = sorted(observed["period"].unique())
    eu27_nuts2_codes = sorted({geo for geo in observed["geo"].unique() if is_eu27_nuts2(geo)})
    eu27_observed = observed[observed["country"].isin(EU27_COUNTRY_CODES)]
    return {
        "code": code,
        "rows": len(wide_table),
        "duplicate_series": int(wide_table.duplicated(series_key_columns(wide_table)).sum()),
        "observations": len(observed),
        "value_min": float(observed["value"].min()) if len(observed) else float("nan"),
        "value_max": float(observed["value"].max()) if len(observed) else float("nan"),
        "years_covered": f"{periods_with_data[0]} to {periods_with_data[-1]}" if periods_with_data else "none",
        "periods_with_data": len(periods_with_data),
        "geo_codes_count": observed["geo"].nunique(),
        # Every 4-character EU27 code with a value in any year, so codes of older NUTS
        # versions are counted too (tab_04 gives the match with the NUTS 2024 list).
        "eu27_nuts2_codes": len(eu27_nuts2_codes),
        "eu27_countries_with_nuts2": eu27_observed.loc[eu27_observed["geo_level"] == "NUTS2", "country"].nunique(),
        "eu27_countries_any_level": eu27_observed["country"].nunique(),
    }


def append_to_pull_log(pull_description: dict, filters: dict, last_update: str) -> None:
    """Append one line to data/raw/pull_log.csv (created with a header on first use)."""
    log_line = pd.DataFrame([{
        "code": pull_description["code"],
        "pull_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "rows": pull_description["rows"],
        "observations": pull_description["observations"],
        "years_covered": pull_description["years_covered"],
        "geo_codes_count": pull_description["geo_codes_count"],
        "eurostat_last_update": last_update,
        "filters": "; ".join(f"{dim}={'+'.join(codes)}" for dim, codes in filters.items()) or "none",
    }])
    log_line.to_csv(PULL_LOG_PATH, mode="a", index=False, header=not PULL_LOG_PATH.exists())


# --------------------------------------------------------------------------- #
# Summary tables
# --------------------------------------------------------------------------- #
def finest_level_by_country(code: str) -> pd.Series:
    """For one dataset: the territorial level each EU27 country reports in the feature years.

    A country is 'NUTS2' if it has at least one NUTS 2 value in every year it
    reports at all; if the finest level changes between years the years are spelled out,
    e.g. 'NUTS1 2015-2019, NUTS2 2020-2025'.
    """
    long_table = add_geo_columns(melt_eurostat_wide_to_long(read_raw_dataset(code)))
    observed = long_table.dropna(subset=["value"]).copy()
    observed["year"] = observed["period"].str[:4].astype(int)
    observed = observed[(observed["year"] >= FIRST_FEATURE_YEAR) & observed["country"].isin(EU27_COUNTRY_CODES)]

    level_rank = {"NUTS2": 0, "NUTS1": 1, "national": 2}
    observed = observed[observed["geo_level"].isin(level_rank)]
    observed["level_rank"] = observed["geo_level"].map(level_rank)
    finest_rank = observed.groupby(["country", "year"])["level_rank"].min().reset_index()
    rank_to_level = {rank: level for level, rank in level_rank.items()}

    description_by_country = {}
    for country in EU27_COUNTRY_CODES:
        country_ranks = finest_rank[finest_rank["country"] == country].sort_values("year")
        if country_ranks.empty:
            description_by_country[country] = "no data"
            continue
        if country_ranks["level_rank"].nunique() == 1:
            description_by_country[country] = rank_to_level[country_ranks["level_rank"].iloc[0]]
            continue
        # The level changes over time: describe each run of consecutive years.
        year_runs = []
        run_start = previous_year = previous_rank = None
        for year, rank in zip(country_ranks["year"], country_ranks["level_rank"]):
            if previous_rank is None:
                run_start = year
            elif rank != previous_rank or year != previous_year + 1:
                year_runs.append((previous_rank, run_start, previous_year))
                run_start = year
            previous_year, previous_rank = year, rank
        year_runs.append((previous_rank, run_start, previous_year))
        description_by_country[country] = ", ".join(
            f"{rank_to_level[rank]} {start}" + (f"-{end}" if end != start else "")
            for rank, start, end in year_runs
        )
    return pd.Series(description_by_country, name=code)


def latest_pull_log_lines() -> pd.DataFrame:
    """The most recent pull-log line of each dataset code (a refresh appends a new line)."""
    if not PULL_LOG_PATH.exists():
        return pd.DataFrame(columns=["pull_date", "eurostat_last_update", "filters"])
    pull_log = pd.read_csv(PULL_LOG_PATH, keep_default_na=False)
    return pull_log.drop_duplicates("code", keep="last").set_index("code")


def build_summary_tables() -> None:
    """Build and save the download summary and the ICT/AI granularity table.

    Everything comes from the cached files and the pull log, so the tables describe the
    data vintage that is actually used, not the state of the Eurostat database today.
    """
    print_section("SUMMARY OF WHAT CAME BACK (computed from data/raw/)")
    pull_log = latest_pull_log_lines()

    summary_rows = []
    for dataset in DATASET_PULLS:
        code = dataset["code"]
        description = describe_pull(code, read_raw_dataset(code))
        logged = pull_log.loc[code] if code in pull_log.index else {}
        summary_rows.append({
            "code": code,
            "group": dataset["group"],
            "content": dataset["content"],
            "filters": logged.get("filters", ""),
            "series_rows": description["rows"],
            "duplicate_series": description["duplicate_series"],
            "observations": description["observations"],
            "value_min": description["value_min"],
            "value_max": description["value_max"],
            "years_covered": description["years_covered"],
            "periods_with_data": description["periods_with_data"],
            "geo_codes": description["geo_codes_count"],
            "eu27_nuts2_codes_all_versions": description["eu27_nuts2_codes"],
            "eu27_countries_with_nuts2": description["eu27_countries_with_nuts2"],
            "eu27_countries_any_level": description["eu27_countries_any_level"],
            "eurostat_last_update": str(logged.get("eurostat_last_update", ""))[:10],
            "pull_date": str(logged.get("pull_date", ""))[:10],
            "access_link": DATA_BROWSER_URL.format(code=code),
        })
    download_summary = pd.DataFrame(summary_rows)
    print(download_summary.drop(columns=["content", "group", "filters", "access_link"]).to_string(index=False))
    print(f"\n  data check: {int(download_summary['duplicate_series'].sum())} duplicate series in "
          f"{len(download_summary)} tables (exact match on dimensions and geo code)")
    save_table(download_summary, "tab_01_download_summary")

    print_section(f"TERRITORIAL LEVEL PER COUNTRY, ICT SURVEY AND AI TABLES (feature years {FIRST_FEATURE_YEAR}+)")
    granularity_table = pd.concat(
        [finest_level_by_country(code) for code in GRANULARITY_REPORT_CODES], axis=1
    )
    granularity_table.index.name = "country"
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(granularity_table.to_string())
    save_table(granularity_table.reset_index(), "tab_02_ict_ai_granularity_by_country")

    print("\nCountries NOT fully at NUTS 2, per table:")
    for code in GRANULARITY_REPORT_CODES:
        not_nuts2 = granularity_table.index[granularity_table[code] != "NUTS2"].tolist()
        details = ", ".join(f"{country} ({granularity_table.loc[country, code]})" for country in not_nuts2)
        print(f"  {code}: {details if details else 'all EU27 countries at NUTS 2'}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    """Download every dataset that is not cached yet, then rebuild the two summary tables."""
    parser = argparse.ArgumentParser(description="Download and cache the Eurostat datasets.")
    parser.add_argument("--refresh", action="store_true",
                        help="re-download datasets even if cached (overwrites data/raw/<code>.csv)")
    parser.add_argument("--only", nargs="+", metavar="CODE",
                        help="restrict the run to these dataset codes")
    arguments = parser.parse_args()

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    selected_pulls = [d for d in DATASET_PULLS if not arguments.only or d["code"] in arguments.only]
    if arguments.only and len(selected_pulls) != len(set(arguments.only)):
        known_codes = [d["code"] for d in DATASET_PULLS]
        sys.exit(f"Unknown dataset code in --only. Known codes: {known_codes}")

    catalogue = None   # Eurostat's table of contents, fetched only if something is downloaded
    for dataset in selected_pulls:
        code = dataset["code"]
        raw_path = RAW_DATA_DIR / f"{code}.csv"
        print_section(f"{code}  |  {dataset['group']}: {dataset['content']}")

        if raw_path.exists() and not arguments.refresh:
            print(f"  cached: {raw_path.relative_to(RAW_DATA_DIR.parents[1])} already exists, not downloaded again")
            continue

        try:
            if catalogue is None:
                catalogue = eurostat.get_toc_df()
            inspect_and_validate(dataset)
        except ValueError:
            raise   # a requested code does not exist: the message already names the dataset
        except Exception as error:  # noqa: BLE001 - any network failure, reported with the dataset code
            raise RuntimeError(f"Could not read the Eurostat metadata of dataset '{code}' "
                               f"({type(error).__name__}: {error}). Check the network connection.") from error
        catalogue_row = catalogue[catalogue["code"].str.lower() == code]
        print(f"  title: {catalogue_row['title'].iloc[0] if len(catalogue_row) else '(not in the catalogue)'}")
        last_update = catalogue_row["last update of data"].iloc[0] if len(catalogue_row) else ""

        wide_table = pull_dataset(dataset)
        check_returned_codes(dataset, wide_table)   # before the old cached file is overwritten
        wide_table.to_csv(raw_path, index=False)
        pull_description = describe_pull(code, wide_table)
        append_to_pull_log(pull_description, dataset["filters"], last_update)
        print(
            f"  pulled {pull_description['rows']} series rows, {pull_description['observations']} observations, "
            f"{pull_description['years_covered']}, {pull_description['geo_codes_count']} geo codes "
            f"({pull_description['eu27_nuts2_codes']} EU27 NUTS 2 codes), "
            f"{pull_description['duplicate_series']} duplicate series -> {raw_path.name}"
        )
        time.sleep(SECONDS_BETWEEN_REQUESTS)

    all_cached = all((RAW_DATA_DIR / f"{d['code']}.csv").exists() for d in DATASET_PULLS)
    if all_cached:
        build_summary_tables()
    else:
        print("\nSummary tables skipped: not every dataset is cached yet (run without --only).")


if __name__ == "__main__":
    main()
