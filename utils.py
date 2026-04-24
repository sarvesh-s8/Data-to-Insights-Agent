"""
utils.py
--------
Column-detection helpers, data loading, and small utilities.
No streamlit or plotting imports here — pure data logic.
"""

import pandas as pd
import numpy as np


# ── Date detection ────────────────────────────────────────────────────────────

def _is_date(val):
    try:
        pd.to_datetime(val)
        return True
    except Exception:
        return False


# ── Column type helpers ───────────────────────────────────────────────────────

def numeric_cols(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include="number").columns.tolist()


def categorical_cols(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=["object", "category", "string"]).columns.tolist()


def guess_col(candidates: list[str], df_cols: list[str]) -> str | None:
    """Return the first candidate that fuzzy-matches a column name (case-insensitive)."""
    lower = {c.lower(): c for c in df_cols}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    return None


# ── File loader ───────────────────────────────────────────────────────────────

def load_file(uploaded_file) -> pd.DataFrame:
    """
    Load a CSV or Excel uploaded file into a DataFrame.
    Automatically tries to parse object columns that look like dates.
    """
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    # Auto-parse date-like string columns
    for col in df.select_dtypes("object").columns:
        if df[col].dropna().head(20).apply(_is_date).mean() > 0.7:
            try:
                df[col] = pd.to_datetime(df[col], errors="coerce")
            except Exception:
                pass

    return df


# ── Column mapping guesser ────────────────────────────────────────────────────

REVENUE_HINTS  = ["revenue", "sales", "amount", "total", "value", "price", "income", "turnover", "gmv"]
GROUP_HINTS    = ["region", "area", "zone", "territory", "location", "store", "branch", "country", "city", "market"]
CATEGORY_HINTS = ["category", "product", "segment", "type", "department", "item", "sku", "brand"]
TIME_HINTS     = ["week", "week_number", "week_start", "date", "month", "period", "quarter", "year", "day", "time", "timestamp"]
UNITS_HINTS    = ["units", "units_sold", "quantity", "qty", "count", "volume", "orders"]
RETURNS_HINTS  = ["returns", "returned", "refunds", "refund", "return_count"]


def auto_guess_columns(df: pd.DataFrame) -> dict:
    """Return a best-guess column mapping dict based on column name heuristics."""
    all_cols = df.columns.tolist()
    num      = numeric_cols(df)
    cat      = categorical_cols(df)

    revenue_col  = guess_col(REVENUE_HINTS,  all_cols) or (num[0]  if num  else all_cols[0])
    group_col    = guess_col(GROUP_HINTS,    all_cols) or (cat[0]  if cat  else all_cols[0])
    category_col = guess_col(CATEGORY_HINTS, all_cols) or (cat[1]  if len(cat) > 1 else all_cols[0])
    time_col     = guess_col(TIME_HINTS,     all_cols) or all_cols[0]
    units_col    = guess_col(UNITS_HINTS,    all_cols)
    returns_col  = guess_col(RETURNS_HINTS,  all_cols)

    return {
        "revenue":  revenue_col,
        "group":    group_col,
        "category": category_col,
        "time":     time_col,
        "units":    units_col,
        "returns":  returns_col,
    }
