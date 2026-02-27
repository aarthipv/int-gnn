"""
Download and prepare real datasets for the trade flow prediction pipeline.

Sources:
    1. CEPII Gravity (free) — bilateral distances & gravity variables
    2. World Bank (free, no API key) — GDP, GDP per capita, Population
    3. UN Comtrade (free tier, API key required) — bilateral trade flows

Usage:
    # Download free datasets (CEPII + World Bank):
    python download_data.py

    # Also download UN Comtrade data (requires free API key):
    python download_data.py --comtrade_key YOUR_SUBSCRIPTION_KEY

    # Limit Comtrade download to specific years/reporters:
    python download_data.py --comtrade_key KEY --years 2021,2022 --reporters 233,76
"""

import argparse
import io
import json
import os
import time
import zipfile

import numpy as np
import pandas as pd
import requests

DATA_DIR = "data"


# ---------------------------------------------------------------------------
# 1. CEPII Gravity
# ---------------------------------------------------------------------------

CEPII_URL = "https://www.cepii.fr/DATA_DOWNLOAD/gravity/data/Gravity_csv_V202211.zip"


def download_cepii(max_retries=3):
    """Download CEPII Gravity dataset (bilateral distances + gravity variables)."""
    out_path = os.path.join(DATA_DIR, "Gravity_V202211.csv")
    zip_path = os.path.join(DATA_DIR, "Gravity_csv_V202211.zip")
    if os.path.exists(out_path):
        print(f"  CEPII already exists: {out_path}")
        return out_path

    print("  Downloading CEPII Gravity dataset (~207 MB, may take a few minutes)...")

    for attempt in range(1, max_retries + 1):
        try:
            print(f"  Attempt {attempt}/{max_retries}...")
            resp = requests.get(CEPII_URL, stream=True, timeout=(30, 600))
            resp.raise_for_status()

            total = int(resp.headers.get("content-length", 0))

            with open(zip_path, "wb") as f:
                downloaded = 0
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded / total * 100
                        print(f"    {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.0f}%)", end="\r")

            print()
            break  # success
        except (requests.exceptions.RequestException, IOError) as e:
            print(f"\n    Download failed: {e}")
            if attempt < max_retries:
                wait = 10 * attempt
                print(f"    Retrying in {wait}s...")
                time.sleep(wait)
            else:
                print("    All retries exhausted.")
                print(f"    You can manually download from:\n    {CEPII_URL}")
                print(f"    Extract the CSV to: {out_path}")
                return None

    print("  Extracting...")
    with zipfile.ZipFile(zip_path) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        print(f"    Files in zip: {csv_names}")
        if not csv_names:
            raise ValueError(f"No CSV found in zip. Contents: {zf.namelist()}")
        # Pick the bilateral Gravity CSV (largest file, contains _o/_d columns)
        # Usually named "Gravity_V202211.csv" — the main bilateral dataset
        gravity_csvs = [n for n in csv_names if "gravity" in n.lower() and "country" not in n.lower()]
        if gravity_csvs:
            target = gravity_csvs[0]
        else:
            # Fall back to largest CSV
            sizes = [(n, zf.getinfo(n).file_size) for n in csv_names]
            target = max(sizes, key=lambda x: x[1])[0]
        print(f"    Extracting: {target}")
        zf.extract(target, DATA_DIR)
        extracted = os.path.join(DATA_DIR, target)
        if extracted != out_path:
            os.rename(extracted, out_path)

    os.remove(zip_path)
    print(f"  Saved: {out_path}")
    return out_path


def load_cepii(path=None):
    """Load and filter CEPII gravity data for 2017-2022."""
    if path is None:
        path = os.path.join(DATA_DIR, "Gravity_V202211.csv")

    print(f"  Loading CEPII from {path}...")
    # Only need specific columns
    cols = [
        "year", "iso3_o", "iso3_d",
        "iso3num_o", "iso3num_d",
        "distw_harmonic", "contig", "comlang_off",
    ]
    df = pd.read_csv(path, usecols=lambda c: c in cols, low_memory=False)
    df = df.rename(columns={"distw_harmonic": "dist", "year": "refYear"})

    # Filter to 2017-2022 (CEPII goes up to 2020, so we'll use what's available)
    df = df[df["refYear"] >= 2017].copy()
    print(f"  CEPII records: {len(df):,} (years {df['refYear'].min()}-{df['refYear'].max()})")
    return df


# ---------------------------------------------------------------------------
# 2. World Bank Indicators
# ---------------------------------------------------------------------------

WB_INDICATORS = {
    "gdp": "NY.GDP.MKTP.CD",       # GDP (current US$)
    "gdpcap": "NY.GDP.PCAP.CD",    # GDP per capita (current US$)
    "pop": "SP.POP.TOTL",          # Population, total
}

WB_API = "https://api.worldbank.org/v2/country/all/indicator/{indicator}?format=json&per_page=10000&date=2016:2022"


def download_world_bank():
    """Download GDP, GDP per capita, and Population from World Bank API."""
    out_path = os.path.join(DATA_DIR, "world_bank.csv")
    if os.path.exists(out_path):
        print(f"  World Bank data already exists: {out_path}")
        return out_path

    all_records = []

    for name, indicator_code in WB_INDICATORS.items():
        print(f"  Downloading World Bank: {name} ({indicator_code})...")
        url = WB_API.format(indicator=indicator_code)
        page = 1

        while True:
            resp = requests.get(f"{url}&page={page}", timeout=60)
            resp.raise_for_status()
            data = resp.json()

            if len(data) < 2 or data[1] is None:
                break

            for record in data[1]:
                country = record.get("country", {})
                all_records.append({
                    "indicator": name,
                    "country_iso3": record.get("countryiso3code", ""),
                    "country_id": country.get("id", ""),
                    "country_name": country.get("value", ""),
                    "year": int(record["date"]) if record["date"] else None,
                    "value": record.get("value"),
                })

            # Check pagination
            meta = data[0]
            total_pages = meta.get("pages", 1)
            print(f"    Page {page}/{total_pages}", end="\r")
            if page >= total_pages:
                break
            page += 1

        print()

    df = pd.DataFrame(all_records)
    df = df.dropna(subset=["value", "year", "country_iso3"])
    df = df[df["country_iso3"] != ""]

    # Pivot so each indicator is a column
    df_pivot = df.pivot_table(
        index=["country_iso3", "country_name", "year"],
        columns="indicator",
        values="value",
    ).reset_index()
    df_pivot.columns.name = None

    df_pivot.to_csv(out_path, index=False)
    print(f"  Saved: {out_path} ({len(df_pivot):,} records)")
    return out_path


def load_world_bank(path=None):
    """Load World Bank indicators."""
    if path is None:
        path = os.path.join(DATA_DIR, "world_bank.csv")
    df = pd.read_csv(path)
    df["year"] = df["year"].astype(int)
    print(f"  World Bank records: {len(df):,}, countries: {df['country_iso3'].nunique()}")
    return df


# ---------------------------------------------------------------------------
# 3. UN Comtrade (requires free API key)
# ---------------------------------------------------------------------------

COMTRADE_API = "https://comtradeapi.un.org/data/v1/get/C/A/HS"


def download_comtrade(api_key, years=None, reporters=None):
    """
    Download bilateral export data from UN Comtrade.

    Free tier: 500 calls/day, 100K records/call.
    Register at https://comtradeplus.un.org/ to get a free subscription key.
    """
    out_path = os.path.join(DATA_DIR, "comtrade_exports.csv")
    if os.path.exists(out_path):
        print(f"  Comtrade data already exists: {out_path}")
        return out_path

    if years is None:
        years = [2017, 2018, 2019, 2020, 2021, 2022]

    all_dfs = []
    call_count = 0

    for year in years:
        print(f"  Downloading Comtrade exports for {year}...")
        params = {
            "subscription-key": api_key,
            "period": str(year),
            "flowCode": "X",         # Exports
            "reporterCode": reporters if reporters else "all",
            "partnerCode": "all",
            "cmdCode": "TOTAL",      # Start with totals; use "AG6" for HS6 detail
            "customsCode": "C00",
            "motCode": "0",
            "partner2Code": "0",
        }

        try:
            resp = requests.get(COMTRADE_API, params=params, timeout=120)
            call_count += 1

            if resp.status_code == 429:
                print("    Rate limited — waiting 60s...")
                time.sleep(60)
                resp = requests.get(COMTRADE_API, params=params, timeout=120)
                call_count += 1

            resp.raise_for_status()
            data = resp.json()

            if "data" in data and data["data"]:
                records = data["data"]
                df_year = pd.DataFrame(records)
                all_dfs.append(df_year)
                print(f"    Got {len(records):,} records for {year}")
            else:
                print(f"    No data for {year}: {data.get('error', 'unknown')}")

        except requests.exceptions.RequestException as e:
            print(f"    Error for {year}: {e}")

        # Rate limit: be polite
        if call_count % 10 == 0:
            time.sleep(2)

    if all_dfs:
        df = pd.concat(all_dfs, ignore_index=True)
        df.to_csv(out_path, index=False)
        print(f"  Saved: {out_path} ({len(df):,} records)")
        return out_path
    else:
        print("  No Comtrade data was downloaded.")
        return None


# ---------------------------------------------------------------------------
# Merge datasets into final trade_data.csv
# ---------------------------------------------------------------------------

def merge_datasets(cepii_path, wb_path, comtrade_path=None):
    """
    Merge all datasets into the format expected by the pipeline.

    Output columns: reporterCode, partnerCode, cmdCode, refYear,
                    gdp_o, gdp_d, gdpcap_o, gdpcap_d, pop_o, pop_d,
                    dist, primaryValue
    """
    print("\nMerging datasets...")

    # Load CEPII
    cepii = load_cepii(cepii_path)

    # Load World Bank
    wb = load_world_bank(wb_path)

    # Merge WB with CEPII for origin country
    merged = cepii.merge(
        wb.rename(columns={
            "country_iso3": "iso3_o",
            "year": "refYear",
            "gdp": "gdp_o",
            "gdpcap": "gdpcap_o",
            "pop": "pop_o",
        })[["iso3_o", "refYear", "gdp_o", "gdpcap_o", "pop_o"]],
        on=["iso3_o", "refYear"],
        how="left",
    )

    # Merge WB for destination country
    merged = merged.merge(
        wb.rename(columns={
            "country_iso3": "iso3_d",
            "year": "refYear",
            "gdp": "gdp_d",
            "gdpcap": "gdpcap_d",
            "pop": "pop_d",
        })[["iso3_d", "refYear", "gdp_d", "gdpcap_d", "pop_d"]],
        on=["iso3_d", "refYear"],
        how="left",
    )

    # Scale GDP to millions USD, Population stays raw
    for col in ["gdp_o", "gdp_d"]:
        if col in merged.columns:
            merged[col] = merged[col] / 1_000_000

    print(f"  CEPII+WB merged: {len(merged):,} rows")

    if comtrade_path and os.path.exists(comtrade_path):
        # Merge Comtrade trade values
        comtrade = pd.read_csv(comtrade_path)
        print(f"  Comtrade records: {len(comtrade):,}")

        # Map Comtrade columns to our schema
        rename_map = {}
        for orig, target in [
            ("reporterCode", "reporterCode"),
            ("partnerCode", "partnerCode"),
            ("cmdCode", "cmdCode"),
            ("period", "refYear"),
            ("primaryValue", "primaryValue"),
            ("refYear", "refYear"),
        ]:
            if orig in comtrade.columns:
                rename_map[orig] = target
        comtrade = comtrade.rename(columns=rename_map)

        # For now, save the merged gravity data separately
        # The Comtrade data structure varies — users may need to adjust the merge
        merged_final = merged.copy()
        merged_final["primaryValue"] = np.nan  # placeholder
        merged_final["cmdCode"] = 0  # placeholder
        merged_final["reporterCode"] = merged_final.get("iso3num_o", range(len(merged_final)))
        merged_final["partnerCode"] = merged_final.get("iso3num_d", range(len(merged_final)))
    else:
        # Without Comtrade, create the gravity-only dataset
        # Users can merge their own trade data later
        merged_final = merged.copy()
        merged_final["reporterCode"] = merged_final.get("iso3num_o", range(len(merged_final)))
        merged_final["partnerCode"] = merged_final.get("iso3num_d", range(len(merged_final)))
        merged_final["cmdCode"] = 0
        merged_final["primaryValue"] = np.nan

    # Select final columns
    final_cols = [
        "reporterCode", "partnerCode", "cmdCode", "refYear",
        "gdp_o", "gdp_d", "gdpcap_o", "gdpcap_d", "pop_o", "pop_d",
        "dist", "primaryValue",
    ]
    existing_cols = [c for c in final_cols if c in merged_final.columns]
    result = merged_final[existing_cols].dropna(subset=["dist"])

    out_path = os.path.join(DATA_DIR, "gravity_wb_merged.csv")
    result.to_csv(out_path, index=False)
    print(f"  Saved merged dataset: {out_path} ({len(result):,} rows)")

    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Download trade prediction datasets")
    parser.add_argument("--comtrade_key", type=str, default=None,
                        help="UN Comtrade API subscription key (free at comtradedeveloper.un.org)")
    parser.add_argument("--years", type=str, default="2017,2018,2019,2020,2021,2022",
                        help="Comma-separated years to download from Comtrade")
    parser.add_argument("--reporters", type=str, default=None,
                        help="Comma-separated reporter country codes for Comtrade")
    parser.add_argument("--skip_cepii", action="store_true",
                        help="Skip CEPII download")
    parser.add_argument("--skip_wb", action="store_true",
                        help="Skip World Bank download")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)

    print("=" * 60)
    print("  Dataset Downloader for Trade Flow Prediction")
    print("=" * 60)

    # 1. CEPII
    cepii_path = None
    if not args.skip_cepii:
        print("\n[1/3] CEPII Gravity Dataset (free)")
        cepii_path = download_cepii()

    # 2. World Bank
    wb_path = None
    if not args.skip_wb:
        print("\n[2/3] World Bank Indicators (free, no API key)")
        wb_path = download_world_bank()

    # 3. UN Comtrade
    comtrade_path = None
    if args.comtrade_key:
        print("\n[3/3] UN Comtrade (free tier, API key provided)")
        years = [int(y) for y in args.years.split(",")]
        download_comtrade(args.comtrade_key, years=years, reporters=args.reporters)
    else:
        print("\n[3/3] UN Comtrade — SKIPPED (no API key)")
        print("  To download trade data, register for a free key at:")
        print("  https://comtradeplus.un.org/")
        print("  Then run: python download_data.py --comtrade_key YOUR_KEY")

    # Merge
    if cepii_path and wb_path:
        merge_datasets(cepii_path, wb_path, comtrade_path)

    print("\nDone!")
    print(f"Data saved in {DATA_DIR}/")


if __name__ == "__main__":
    main()
