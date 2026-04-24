"""
profiler.py
-----------
Builds a rich JSON-serialisable data profile from a DataFrame + column mapping.
This is the payload sent to Claude — the richer it is, the better the insights.
Also contains both anomaly-detection strategies:
  • Z-score   (fast, statistical, no extra deps)
  • IsolationForest (ML-based, catches non-linear anomalies, sklearn required)
"""

import numpy as np
import pandas as pd


# ── Z-score anomaly detection ─────────────────────────────────────────────────

def detect_anomalies_zscore(df: pd.DataFrame, group_col: str,
                             category_col: str, time_col: str,
                             revenue_col: str, threshold: float = 1.8) -> list[dict]:
    """
    Flag revenue values that deviate > `threshold` standard deviations
    from the mean within each (group, category) time series.
    """
    anomalies = []
    try:
        for (grp, cat), chunk in df.groupby([group_col, category_col]):
            series = chunk.groupby(time_col)[revenue_col].sum().sort_index()
            if len(series) < 4:
                continue
            mean, std = series.mean(), series.std()
            if std == 0:
                continue
            z = (series - mean) / std
            for t, z_val in z.items():
                if abs(z_val) > threshold:
                    anomalies.append({
                        "method":    "zscore",
                        "group":     str(grp),
                        "category":  str(cat),
                        "period":    str(t),
                        "z_score":   round(float(z_val), 2),
                        "direction": "spike" if z_val > 0 else "drop",
                        "value":     round(float(series[t]), 2),
                        "avg":       round(float(mean), 2),
                        "deviation_pct": round(float((series[t] - mean) / mean * 100), 1),
                    })
    except Exception:
        pass

    return sorted(anomalies, key=lambda x: abs(x["z_score"]), reverse=True)


# ── IsolationForest anomaly detection ─────────────────────────────────────────

def detect_anomalies_isolation_forest(df: pd.DataFrame, group_col: str,
                                       category_col: str, time_col: str,
                                       revenue_col: str,
                                       contamination: float = 0.05) -> list[dict]:
    """
    Use sklearn IsolationForest on (group × category) aggregated revenue.
    Treats each (group, category) pair as a feature vector over time.
    Falls back gracefully if sklearn is not installed.
    """
    try:
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        return []

    anomalies = []
    try:
        pivot = (
            df.groupby([time_col, group_col, category_col])[revenue_col]
            .sum()
            .unstack([group_col, category_col], fill_value=0)
        )
        if len(pivot) < 6:
            return []

        scaler = StandardScaler()
        X = scaler.fit_transform(pivot.values)

        model = IsolationForest(contamination=contamination, random_state=42)
        preds = model.fit_predict(X)          # -1 = anomaly
        scores = model.decision_function(X)   # lower = more anomalous

        for i, (period, pred) in enumerate(zip(pivot.index, preds)):
            if pred == -1:
                # Find the column (group, category) with the highest deviation in this row
                row = pivot.iloc[i]
                col_idx = (row - pivot.mean()).abs().idxmax()
                grp, cat = col_idx
                anomalies.append({
                    "method":         "isolation_forest",
                    "period":         str(period),
                    "group":          str(grp),
                    "category":       str(cat),
                    "anomaly_score":  round(float(scores[i]), 4),
                    "value":          round(float(row[col_idx]), 2),
                    "avg":            round(float(pivot[col_idx].mean()), 2),
                })
    except Exception:
        pass

    return sorted(anomalies, key=lambda x: x["anomaly_score"])


# ── Main profile builder ──────────────────────────────────────────────────────

def build_data_profile(df: pd.DataFrame, cols: dict,
                        anomaly_method: str = "zscore") -> dict:
    """
    Build a rich profile dict from the DataFrame using the column mapping.

    Parameters
    ----------
    df              : input DataFrame
    cols            : mapping with keys revenue, group, category, time,
                      and optional units, returns
    anomaly_method  : "zscore" | "isolation_forest" | "both"

    Returns
    -------
    dict  — JSON-serialisable profile ready to send to Claude
    """
    revenue_col  = cols["revenue"]
    group_col    = cols["group"]
    category_col = cols["category"]
    time_col     = cols["time"]
    units_col    = cols.get("units")
    returns_col  = cols.get("returns")

    profile: dict = {
        "shape":          {"rows": len(df), "columns": len(df.columns)},
        "all_columns":    df.columns.tolist(),
        "mapped_columns": {k: v for k, v in cols.items() if v},
        "time_periods":   sorted([str(x) for x in df[time_col].unique()]),
        "num_periods":    int(df[time_col].nunique()),
        "groups":         sorted([str(x) for x in df[group_col].unique()]),
        "categories":     sorted([str(x) for x in df[category_col].unique()]),
    }

    # ── Revenue stats ─────────────────────────────────────────────────────
    profile["revenue"] = {
        "total":        round(float(df[revenue_col].sum()), 2),
        "mean_per_row": round(float(df[revenue_col].mean()), 2),
        "std":          round(float(df[revenue_col].std()), 2),
        "min":          round(float(df[revenue_col].min()), 2),
        "max":          round(float(df[revenue_col].max()), 2),
    }

    # ── By group ──────────────────────────────────────────────────────────
    grp = df.groupby(group_col)[revenue_col].agg(["sum", "mean", "std"]).round(2)
    profile["by_group"] = {
        str(k): {"total": v["sum"], "avg": v["mean"], "std": v["std"]}
        for k, v in grp.iterrows()
    }

    # ── By category ───────────────────────────────────────────────────────
    cat = df.groupby(category_col)[revenue_col].agg(["sum", "mean"]).round(2)
    profile["by_category"] = {
        str(k): {"total": v["sum"], "avg": v["mean"]}
        for k, v in cat.iterrows()
    }

    # ── Time trend ────────────────────────────────────────────────────────
    time_rev = df.groupby(time_col)[revenue_col].sum().sort_index()
    vals = time_rev.values.astype(float)
    if len(vals) >= 2:
        slope = float(np.polyfit(np.arange(len(vals)), vals, 1)[0])
        pct_change = round((vals[-1] - vals[0]) / vals[0] * 100, 1) if vals[0] != 0 else 0
        pop_changes = {
            str(t): round(float((vals[i] - vals[i - 1]) / vals[i - 1] * 100), 1)
            for i, t in enumerate(time_rev.index)
            if i > 0 and vals[i - 1] != 0
        }
        profile["trend"] = {
            "slope":                    round(slope, 2),
            "direction":                "upward" if slope > 0 else "downward",
            "pct_change_over_period":   pct_change,
            "period_over_period_changes": pop_changes,
            "best_period":              str(time_rev.idxmax()),
            "worst_period":             str(time_rev.idxmin()),
        }

    # ── Per-group growth (first → last period) ────────────────────────────
    grp_time = df.groupby([time_col, group_col])[revenue_col].sum().unstack(fill_value=0)
    grp_growth = {}
    for g in grp_time.columns:
        v = grp_time[g].values.astype(float)
        if len(v) >= 2 and v[0] != 0:
            grp_growth[str(g)] = round(float((v[-1] - v[0]) / v[0] * 100), 1)
    profile["group_growth_pct"] = grp_growth

    # ── Group × category cross-tab ────────────────────────────────────────
    cross = df.groupby([group_col, category_col])[revenue_col].sum().round(2)
    profile["group_x_category"] = {
        f"{g}|{c}": round(float(v), 2) for (g, c), v in cross.items()
    }

    # ── Revenue share per group ───────────────────────────────────────────
    shares = df.groupby(group_col)[revenue_col].sum() / df[revenue_col].sum() * 100
    profile["group_revenue_share_pct"] = {
        str(k): round(float(v), 1) for k, v in shares.items()
    }

    # ── Optional: units & returns ─────────────────────────────────────────
    if units_col:
        total_units = df[units_col].sum()
        profile["units"] = {
            "total":               int(total_units),
            "avg_revenue_per_unit": round(float(df[revenue_col].sum() / total_units), 2)
                                    if total_units > 0 else 0,
        }
    if returns_col and units_col:
        total_units = df[units_col].sum()
        profile["returns"] = {
            "total":           int(df[returns_col].sum()),
            "return_rate_pct": round(float(df[returns_col].sum() / total_units * 100), 2)
                               if total_units > 0 else 0,
            "by_group": {
                str(k): round(float(v), 2)
                for k, v in (
                    df.groupby(group_col)[returns_col].sum()
                    / df.groupby(group_col)[units_col].sum() * 100
                ).items()
            },
        }

    # ── Anomaly detection ─────────────────────────────────────────────────
    anomalies = []
    if anomaly_method in ("zscore", "both"):
        anomalies += detect_anomalies_zscore(
            df, group_col, category_col, time_col, revenue_col
        )
    if anomaly_method in ("isolation_forest", "both"):
        anomalies += detect_anomalies_isolation_forest(
            df, group_col, category_col, time_col, revenue_col
        )

    # Deduplicate by (group, category, period) keeping highest severity
    seen = {}
    for a in anomalies:
        key = (a["group"], a["category"], a["period"])
        if key not in seen or abs(a.get("z_score", 0)) > abs(seen[key].get("z_score", 0)):
            seen[key] = a
    profile["anomalies"] = sorted(seen.values(),
                                   key=lambda x: abs(x.get("z_score", x.get("anomaly_score", 0))),
                                   reverse=True)[:8]

    return profile
