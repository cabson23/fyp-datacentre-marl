"""
validate_ci.py
==============
Validates all 10 carbon intensity CSV files for SustainDC compatibility.
Run this after fetch_entsoe.py and construct_ci.py to confirm everything
is correct before training.

USAGE:
    python validate_ci.py

CHECKS:
  - File exists
  - Correct columns in correct order
  - Exactly 8760 rows (one full year hourly)
  - No NaN values
  - avg_CI is positive and within a plausible range (5 - 1000 gCO2/kWh)
  - Timestamps are hourly and contiguous
  - Generation values are non-negative
"""

import os
import sys
import pandas as pd
import numpy as np

CI_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "CarbonIntensity")

EXPECTED_COLS = ["timestamp", "WND", "SUN", "WAT", "OIL", "NG", "COL", "NUC", "OTH", "avg_CI"]

EXPECTED_FILES = {
    # All real measured data from ENTSO-E Transparency Platform (2024)
    "NO_Oslo.csv":        (5,   100),   # hydro dominant
    "SE_Stockholm.csv":   (5,   150),   # hydro + nuclear
    "FR_Paris.csv":       (20,  200),   # nuclear dominant
    "ES_Madrid.csv":      (50,  450),   # wind + solar + gas
    "DK_Copenhagen.csv":  (50,  500),   # wind + gas
    "NL_Amsterdam.csv":   (100, 500),   # gas + wind
    "IT_Milan.csv":       (150, 600),   # gas + renewables
    "DE_Frankfurt.csv":   (50,  600),   # mixed (post-nuclear phaseout)
    "CZ_Prague.csv":      (200, 700),   # coal + nuclear
    "PL_Warsaw.csv":      (300, 900),   # coal dominant
}

def validate_file(filepath, ci_range):
    errors = []
    warnings = []

    if not os.path.exists(filepath):
        return [f"FILE NOT FOUND: {filepath}"], []

    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        return [f"Could not read CSV: {e}"], []

    # Column check
    if list(df.columns) != EXPECTED_COLS:
        errors.append(f"Columns mismatch. Got: {list(df.columns)}")

    # Row count
    if len(df) != 8760:
        errors.append(f"Expected 8760 rows, got {len(df)}")
    elif len(df) == 8760:
        pass  # good

    # NaN check
    nan_counts = df.isnull().sum()
    for col, count in nan_counts.items():
        if count > 0:
            errors.append(f"Column '{col}' has {count} NaN values")

    # avg_CI range
    if "avg_CI" in df.columns:
        mean_ci = df["avg_CI"].mean()
        lo, hi = ci_range
        if mean_ci < lo or mean_ci > hi:
            warnings.append(f"avg_CI mean={mean_ci:.1f} outside expected range [{lo}, {hi}]")

        if df["avg_CI"].min() < 0:
            errors.append(f"avg_CI has negative values (min={df['avg_CI'].min():.1f})")

        if df["avg_CI"].max() > 1200:
            warnings.append(f"avg_CI max={df['avg_CI'].max():.1f} seems very high")

    # Non-negative generation
    gen_cols = ["WND", "SUN", "WAT", "OIL", "NG", "COL", "NUC", "OTH"]
    for col in gen_cols:
        if col in df.columns and (df[col] < 0).any():
            errors.append(f"Column '{col}' has negative values")

    # Timestamp continuity
    if "timestamp" in df.columns:
        try:
            ts = pd.to_datetime(df["timestamp"], utc=True)
            diffs = ts.diff().dropna()
            non_hourly = (diffs != pd.Timedelta("1H")).sum()
            if non_hourly > 0:
                errors.append(f"{non_hourly} timestamp gaps (expected all 1H intervals)")
        except Exception as e:
            warnings.append(f"Could not parse timestamps: {e}")

    return errors, warnings


def main():
    print("\n" + "="*60)
    print("SustainDC Carbon Intensity File Validator")
    print("="*60)

    all_ok = True

    for filename, ci_range in EXPECTED_FILES.items():
        filepath = os.path.join(CI_DIR, filename)
        errors, warnings = validate_file(filepath, ci_range)

        status = "✓ OK" if not errors else "✗ FAIL"
        print(f"\n{status}  {filename}")

        if not errors and not warnings:
            # Print summary stats
            df = pd.read_csv(filepath)
            print(f"       avg_CI: mean={df['avg_CI'].mean():.1f}  "
                  f"min={df['avg_CI'].min():.1f}  "
                  f"max={df['avg_CI'].max():.1f}  gCO2/kWh")

        for e in errors:
            print(f"       ERROR:   {e}")
            all_ok = False

        for w in warnings:
            print(f"       WARNING: {w}")

    print("\n" + "="*60)
    if all_ok:
        print("All files valid. Ready to use with SustainDC.")
        print("\nNext step: update your location config in SustainDC.")
        print("See update_sustaindc_config.py for instructions.")
    else:
        print("Some files have errors. Fix them before training.")
        sys.exit(1)

    # Print CI comparison table
    print("\n── Carbon Intensity Summary ─────────────────────────────────")
    print(f"  {'Location':<25} {'Mean CI':>10} {'Min CI':>8} {'Max CI':>8}")
    print("  " + "-"*55)

    ci_summaries = []
    for filename in EXPECTED_FILES:
        filepath = os.path.join(CI_DIR, filename)
        if os.path.exists(filepath):
            df = pd.read_csv(filepath)
            loc = filename.replace(".csv", "")
            ci_summaries.append((df["avg_CI"].mean(), loc,
                                  df["avg_CI"].min(), df["avg_CI"].max()))

    for mean_ci, loc, min_ci, max_ci in sorted(ci_summaries):
        print(f"  {loc:<25} {mean_ci:>9.1f}  {min_ci:>7.1f}  {max_ci:>7.1f}")

    if ci_summaries:
        all_means = [x[0] for x in ci_summaries]
        ratio = max(all_means) / min(all_means)
        print(f"\n  CI variation ratio: {ratio:.1f}x  "
              f"(SustainDC paper US-only was ~14x)")


if __name__ == "__main__":
    main()





