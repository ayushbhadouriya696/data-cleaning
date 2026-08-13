"""
Data Cleaning & Reporting Automation
-------------------------------------
A reusable pipeline that:
 1. Profiles a raw CSV (missingness, duplicates, dtype issues)
 2. Cleans it (standardizes text, parses dates, fixes categorical inconsistencies,
    handles missing values, removes duplicates, fixes bad values)
 3. Logs every action taken (for auditability)
 4. Produces before/after summary stats + chart-ready data for the report

Run: python autoclean.py <input_csv> <output_dir>
"""
import sys
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# Canonical lookup maps for known inconsistent categorical fields.
# In a real deployment these would come from a config file / data dictionary.
# ---------------------------------------------------------------------
COUNTRY_MAP = {
    "usa": "United States", "u.s.a.": "United States", "us": "United States",
    "united states": "United States",
    "uk": "United Kingdom", "u.k.": "United Kingdom", "england": "United Kingdom",
    "united kingdom": "United Kingdom",
    "canada": "Canada", "ca": "Canada",
    "india": "India", "in": "India",
    "australia": "Australia", "au": "Australia",
}
CATEGORY_MAP = {
    "electronics": "Electronics",
    "apparel": "Apparel",
    "home & garden": "Home & Garden", "home and garden": "Home & Garden", "home&garden": "Home & Garden",
    "sports": "Sports",
    "beauty": "Beauty",
}
PAYMENT_MAP = {
    "credit card": "Credit Card",
    "paypal": "PayPal",
    "debit card": "Debit Card",
    "bank transfer": "Bank Transfer",
}
STATUS_MAP = {
    "completed": "Completed",
    "cancelled": "Cancelled",
    "pending": "Pending",
    "refunded": "Refunded",
}


def norm_key(x):
    if pd.isna(x):
        return x
    return re.sub(r"\s+", " ", str(x).strip().lower())


def map_category(series: pd.Series, mapping: dict) -> pd.Series:
    return series.map(lambda x: mapping.get(norm_key(x), str(x).strip() if pd.notna(x) else x))


def parse_mixed_dates(series: pd.Series):
    """Try several known formats per value; fall back to pandas' general parser."""
    formats = ["%Y-%m-%d", "%m/%d/%Y", "%d-%m-%Y", "%B %d, %Y"]

    def parse_one(val):
        if pd.isna(val):
            return pd.NaT
        val = str(val).strip()
        for fmt in formats:
            try:
                return pd.to_datetime(val, format=fmt)
            except ValueError:
                continue
        return pd.to_datetime(val, errors="coerce")

    return series.map(parse_one)


def profile(df: pd.DataFrame) -> dict:
    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "missing_by_column": {c: int(df[c].isna().sum()) for c in df.columns},
        "total_missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def run_pipeline(input_csv: str, output_dir: str):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def record(step, detail):
        log.append({"step": step, "detail": detail})
        print(f"[{step}] {detail}")

    df = pd.read_csv(input_csv)
    before_profile = profile(df)
    record("load", f"Loaded {before_profile['n_rows']} rows, {before_profile['n_cols']} columns from {input_csv}")

    # 1. Standardize whitespace/case-sensitive ID and name fields
    df["OrderID"] = df["OrderID"].astype(str).str.strip()
    n_bad_ids = int(df["OrderID"].str.contains(r"^\s|\s$", regex=True, na=False).sum())
    df["CustomerName"] = df["CustomerName"].astype(str).str.strip()
    df["CustomerName"] = df["CustomerName"].apply(lambda s: s.title() if s else s)
    record("standardize_text", "Trimmed whitespace on OrderID/CustomerName; standardized name casing to Title Case")

    # 2. Normalize inconsistent categorical fields to canonical values
    df["Country"] = map_category(df["Country"], COUNTRY_MAP)
    df["Category"] = map_category(df["Category"], CATEGORY_MAP)
    df["PaymentMethod"] = map_category(df["PaymentMethod"], PAYMENT_MAP)
    df["OrderStatus"] = map_category(df["OrderStatus"], STATUS_MAP)
    record("normalize_categories", "Mapped inconsistent spellings/casing in Country, Category, PaymentMethod, OrderStatus to canonical values")

    # 3. Parse mixed-format dates into a single ISO format
    n_dates_missing_before = int(df["OrderDate"].isna().sum())
    df["OrderDate"] = parse_mixed_dates(df["OrderDate"])
    n_dates_missing_after_parse = int(df["OrderDate"].isna().sum())
    record("parse_dates", f"Parsed 4 mixed date formats into a single datetime type ({n_dates_missing_after_parse} still missing/unparseable)")

    # 4. Fix invalid numeric values (negative amounts are data-entry errors here)
    n_negative = int((df["Amount"] < 0).sum())
    df["Amount"] = df["Amount"].abs()
    record("fix_invalid_values", f"Corrected {n_negative} negative Amount values (data-entry sign errors) to positive")

    # 5. Handle missing values
    #    - Quantity: impute with column median (discrete, low variance)
    #    - Amount: impute with category-level median (more accurate than global)
    #    - Email: leave as explicit missing marker (do not fabricate contact info)
    #    - OrderDate: leave as missing (cannot be safely inferred)
    q_missing = int(df["Quantity"].isna().sum())
    df["Quantity"] = df["Quantity"].fillna(df["Quantity"].median())

    amt_missing = int(df["Amount"].isna().sum())
    df["Amount"] = df.groupby("Category")["Amount"].transform(lambda s: s.fillna(s.median()))
    df["Amount"] = df["Amount"].fillna(df["Amount"].median())  # safety net

    df["Email"] = df["Email"].where(df["Email"].notna(), "MISSING")
    record("handle_missing", f"Imputed Quantity (median, {q_missing} cells) and Amount (category median, {amt_missing} cells); "
                              f"flagged missing Email as 'MISSING' rather than fabricating; left unparseable OrderDate as null")

    # 6. Remove duplicate rows (exact full-row duplicates)
    dupes_before = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    record("remove_duplicates", f"Removed {dupes_before} exact duplicate rows")

    # 7. Also flag duplicate OrderIDs that are NOT full-row duplicates (possible re-used ID / data issue)
    dup_id_mask = df.duplicated(subset=["OrderID"], keep=False)
    n_dup_ids = int(dup_id_mask.sum())
    df["Flag_DuplicateOrderID"] = dup_id_mask
    record("flag_duplicate_ids", f"Flagged {n_dup_ids} rows sharing an OrderID with another row (kept for review, not auto-removed)")

    # 8. Final dtype enforcement
    df["Quantity"] = df["Quantity"].astype(int)
    df["Amount"] = df["Amount"].round(2)

    after_profile = profile(df)

    df.to_csv(out / "orders_clean.csv", index=False)

    summary = {
        "input_file": input_csv,
        "before": before_profile,
        "after": after_profile,
        "log": log,
        "negative_amounts_fixed": n_negative,
        "quantity_imputed": q_missing,
        "amount_imputed": amt_missing,
        "duplicate_rows_removed": dupes_before,
        "duplicate_order_ids_flagged": n_dup_ids,
    }
    with open(out / "cleaning_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    record("done", f"Clean file written to {out/'orders_clean.csv'}; summary written to {out/'cleaning_summary.json'}")
    return df, summary


if __name__ == "__main__":
    input_csv = sys.argv[1] if len(sys.argv) > 1 else "data/orders_raw.csv"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "output"
    run_pipeline(input_csv, output_dir)
