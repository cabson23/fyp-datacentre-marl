"""
fetch_entsoe.py
===============
Fetches hourly generation-by-source data for 10 European locations
from the ENTSO-E Transparency Platform and converts to SustainDC
carbon intensity format. All data is real measured generation for 2024.

NOTE ON YEAR CHOICE:
    Weather files are TMY (Typical Meteorological Year) — not tied to any
    specific calendar year. CI data year therefore does not need to match.
    2024 is used as the most recent complete year of ENTSO-E data, reflecting
    current European grid conditions (post-German nuclear phaseout Apr 2023).

SETUP (run once):
    pip install entsoe-py pandas

ENTSO-E API KEY:
    1. Register free at https://transparency.entsoe.eu
    2. Go to My Account > Web API Security Token
    3. Paste the token into API_KEY below (or set env var ENTSOE_API_KEY)

OUTPUT:
    data/CarbonIntensity/NO_Oslo.csv        hydro dominant
    data/CarbonIntensity/SE_Stockholm.csv   hydro + nuclear
    data/CarbonIntensity/FR_Paris.csv       nuclear dominant
    data/CarbonIntensity/ES_Madrid.csv      wind + solar + gas
    data/CarbonIntensity/DK_Copenhagen.csv  wind + gas
    data/CarbonIntensity/NL_Amsterdam.csv   gas + wind
    data/CarbonIntensity/IT_Milan.csv       gas + renewables
    data/CarbonIntensity/DE_Frankfurt.csv   mixed (post-nuclear phaseout)
    data/CarbonIntensity/CZ_Prague.csv      coal + nuclear
    data/CarbonIntensity/PL_Warsaw.csv      coal dominant

BIDDING ZONE NOTES:
    NO_2  = Norway South (Oslo bidding zone)
    SE_3  = Sweden Central (Stockholm bidding zone)
    DK_2  = Denmark East (Copenhagen bidding zone)
    IT    = Italy (whole country)
    NL    = Netherlands (Amsterdam)
    DE_LU = Germany-Luxembourg (Frankfurt)
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
from entsoe import EntsoePandasClient

# ── Configuration ─────────────────────────────────────────────────────────────

API_KEY = os.environ.get("ENTSOE_API_KEY", "YOUR_API_KEY_HERE")

# Year to fetch — must match your weather EPW files
YEAR = 2024
START = pd.Timestamp(f"{YEAR}-01-01", tz="Europe/Brussels")
END   = pd.Timestamp(f"{YEAR}-12-31 23:00", tz="Europe/Brussels")

# ENTSO-E bidding zone codes → SustainDC location key
LOCATIONS = {
    "NO_Oslo":       "NO_2",   # Norway South — Oslo bidding zone
    "SE_Stockholm":  "SE_3",   # Sweden Central — Stockholm bidding zone
    "FR_Paris":      "FR",     # France
    "ES_Madrid":     "ES",     # Spain
    "DK_Copenhagen": "DK_2",   # Denmark East — Copenhagen bidding zone
    "NL_Amsterdam":  "NL",     # Netherlands
    "IT_Milan":      "IT",     # Italy
    "DE_Frankfurt":  "DE_LU",  # Germany-Luxembourg bidding zone
    "CZ_Prague":     "CZ",     # Czech Republic
    "PL_Warsaw":     "PL",     # Poland
}

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "CarbonIntensity")

# ── Carbon intensity factors (gCO2/kWh) ──────────────────────────────────────
# Source: IPCC 2014 lifecycle assessments (median values)

CI_FACTORS = {
    "Fossil Hard coal":             820,
    "Fossil Brown coal/Lignite":    820,
    "Fossil Coal-derived gas":      820,
    "Fossil Gas":                   490,
    "Fossil Oil":                   650,
    "Fossil Oil shale":             650,
    "Fossil Peat":                  380,
    "Nuclear":                       12,
    "Hydro Run-of-river and poundage": 24,
    "Hydro Water Reservoir":          24,
    "Hydro Pumped Storage":           24,
    "Wind Onshore":                   11,
    "Wind Offshore":                  12,
    "Solar":                          45,
    "Biomass":                       230,
    "Waste":                         330,
    "Geothermal":                     38,
    "Other renewable":                50,
    "Other":                         300,
}

# Map ENTSO-E source names to SustainDC columns
SOURCE_MAP = {
    "Wind Onshore":   "WND",
    "Wind Offshore":  "WND",
    "Solar":          "SUN",
    "Hydro Run-of-river and poundage": "WAT",
    "Hydro Water Reservoir":           "WAT",
    "Hydro Pumped Storage":            "WAT",
    "Fossil Oil":     "OIL",
    "Fossil Oil shale": "OIL",
    "Fossil Gas":     "NG",
    "Fossil Coal-derived gas": "NG",
    "Fossil Hard coal": "COL",
    "Fossil Brown coal/Lignite": "COL",
    "Fossil Peat":    "COL",
    "Nuclear":        "NUC",
    "Biomass":        "OTH",
    "Waste":          "OTH",
    "Geothermal":     "OTH",
    "Other renewable": "OTH",
    "Other":          "OTH",
}

# ── Functions ─────────────────────────────────────────────────────────────────

def fetch_generation(client, country_code):
    """Fetch actual generation per production type for the full year."""
    print(f"  Fetching generation data for {country_code}...")
    try:
        df = client.query_generation(country_code, start=START, end=END, psr_type=None)
    except Exception as e:
        print(f"  ERROR fetching {country_code}: {e}")
        return None

    # entsoe-py returns MultiIndex columns for some zones — flatten
    if isinstance(df.columns, pd.MultiIndex):
        # Take the 'Actual Aggregated' level if present, else first level
        if "Actual Aggregated" in df.columns.get_level_values(1):
            df = df.xs("Actual Aggregated", axis=1, level=1)
        else:
            df = df.iloc[:, df.columns.get_level_values(1) == df.columns.get_level_values(1)[0]]
            df.columns = df.columns.get_level_values(0)

    return df


def generation_to_sustaindc(gen_df, location_name):
    """Convert raw generation DataFrame to SustainDC CI format."""

    # Resample to hourly if finer resolution
    gen_df = gen_df.resample("1H").mean()

    # Build SustainDC columns
    out = pd.DataFrame(index=gen_df.index)
    out["WND"] = 0.0
    out["SUN"] = 0.0
    out["WAT"] = 0.0
    out["OIL"] = 0.0
    out["NG"]  = 0.0
    out["COL"] = 0.0
    out["NUC"] = 0.0
    out["OTH"] = 0.0

    for source_col in gen_df.columns:
        sustaindc_col = SOURCE_MAP.get(source_col, "OTH")
        out[sustaindc_col] += gen_df[source_col].fillna(0)

    # Calculate avg_CI
    total_gen = out[["WND","SUN","WAT","OIL","NG","COL","NUC","OTH"]].sum(axis=1)
    total_gen = total_gen.replace(0, np.nan)  # avoid divide by zero

    # Weighted average carbon intensity
    ci_cols = {"WND": 11, "SUN": 45, "WAT": 24, "OIL": 650,
               "NG": 490, "COL": 820, "NUC": 12, "OTH": 300}
    weighted = sum(out[col] * factor for col, factor in ci_cols.items())
    out["avg_CI"] = (weighted / total_gen).round(3)

    # Forward-fill then backward-fill any gaps (missing data periods)
    out = out.fillna(method="ffill").fillna(method="bfill")

    # Filter to exactly YEAR
    out = out[out.index.year == YEAR]

    # Ensure we have 8760 rows (fill missing hours if any)
    full_index = pd.date_range(
        start=f"{YEAR}-01-01 00:00:00+00:00",
        periods=8760, freq="1H", tz="UTC"
    )
    out.index = out.index.tz_convert("UTC")
    out = out.reindex(full_index, method="nearest")

    # Format timestamp like existing SustainDC files
    out.index.name = "timestamp"
    out = out.reset_index()
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S+00:00")

    # Round MW values to integers
    for col in ["WND","SUN","WAT","OIL","NG","COL","NUC","OTH"]:
        out[col] = out[col].round(0).astype(int)

    return out


def main():
    if API_KEY == "YOUR_API_KEY_HERE":
        print("\nERROR: Please set your ENTSO-E API key.")
        print("  Option 1: Edit API_KEY in this file")
        print("  Option 2: export ENTSOE_API_KEY='your_key_here'")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    client = EntsoePandasClient(api_key=API_KEY)

    for location_name, country_code in LOCATIONS.items():
        print(f"\nProcessing {location_name} ({country_code})...")

        gen_df = fetch_generation(client, country_code)
        if gen_df is None:
            print(f"  Skipping {location_name} due to fetch error.")
            continue

        out_df = generation_to_sustaindc(gen_df, location_name)

        out_path = os.path.join(OUTPUT_DIR, f"{location_name}.csv")
        out_df.to_csv(out_path, index=False)
        print(f"  Saved {len(out_df)} rows to {out_path}")
        print(f"  avg_CI range: {out_df['avg_CI'].min():.1f} - {out_df['avg_CI'].max():.1f} gCO2/kWh")
        print(f"  avg_CI mean:  {out_df['avg_CI'].mean():.1f} gCO2/kWh")

    print("\nDone. Run validate_ci.py to check all files.")


if __name__ == "__main__":
    main()









