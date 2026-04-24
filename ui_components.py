"""
ui_components.py
----------------
Reusable Streamlit UI blocks:
  • inject_styles()         — global CSS
  • render_kpis()           — top KPI metric row
  • render_column_mapper()  — 3-column dropdowns for column mapping
  • render_insights()       — insight cards + per-insight charts
  • render_recommendations()— recommendation cards
  • render_qa()             — natural-language Q&A box
"""

import json
import streamlit as st
import pandas as pd

from utils import numeric_cols, categorical_cols, guess_col
from utils import (REVENUE_HINTS, GROUP_HINTS, CATEGORY_HINTS,
                   TIME_HINTS, UNITS_HINTS, RETURNS_HINTS)
from charts import render_insight_chart


# ── CSS ───────────────────────────────────────────────────────────────────────

def inject_styles() -> None:
    st.markdown("""
<style>
    .insight-card {
        border-left: 4px solid #7c6af7;
        border-radius: 0 8px 8px 0;
        padding: 14px 18px; margin: 8px 0;
        background: rgba(124,106,247,0.08);
    }
    .rec-card {
        border-left: 4px solid #4caf70;
        border-radius: 0 8px 8px 0;
        padding: 14px 18px; margin: 8px 0;
        background: rgba(76,175,112,0.08);
    }
    .insight-label {
        display: inline-block; font-size: 0.72em; font-weight: 600;
        padding: 2px 8px; border-radius: 10px; margin-bottom: 6px;
        text-transform: uppercase; letter-spacing: 0.05em;
    }
    .label-trend       { background:#3b2fa0; color:#c4b8ff; }
    .label-anomaly     { background:#7a1e1e; color:#ffb3b3; }
    .label-opportunity { background:#1a4d2e; color:#a3f0b8; }
    .label-performance { background:#5a3a00; color:#ffd580; }
    .label-risk        { background:#6b1f1f; color:#ffcccc; }
    .label-pattern     { background:#1a3a4d; color:#80d4f0; }
    .exec-box {
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 10px; padding: 18px 22px; margin-bottom: 20px;
        background: rgba(255,255,255,0.03);
        font-size: 1.05em; line-height: 1.7;
    }
    h1, h2, h3 { color: #e0e0f0 !important; }
</style>
""", unsafe_allow_html=True)


# ── KPI row ───────────────────────────────────────────────────────────────────

def render_kpis(df: pd.DataFrame, cols: dict) -> None:
    revenue_col  = cols["revenue"]
    group_col    = cols["group"]
    category_col = cols["category"]
    time_col     = cols["time"]

    st.markdown("### 📈 Overview")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Revenue", f"${df[revenue_col].sum():,.0f}")
    k2.metric("Time Periods",  str(df[time_col].nunique()))
    k3.metric("Groups",        str(df[group_col].nunique()))
    k4.metric("Categories",    str(df[category_col].nunique()))
    k5.metric("Rows",          f"{len(df):,}")


# ── Column mapper ─────────────────────────────────────────────────────────────

NONE_LABEL = "— none —"


def render_column_mapper(df: pd.DataFrame) -> dict:
    """
    Render the 3-column dropdown UI for mapping CSV columns.
    Returns a cols_map dict with keys: revenue, group, category, time,
    and optionally units, returns (None if not selected).
    """
    st.markdown("### 🗂 Map Your Columns")
    st.caption("Auto-guessed from column names — adjust if needed.")

    all_cols = df.columns.tolist()
    num      = numeric_cols(df)
    cat      = categorical_cols(df)

    col1, col2, col3 = st.columns(3)

    with col1:
        rev_guess = guess_col(REVENUE_HINTS, all_cols) or (num[0] if num else all_cols[0])
        revenue_col = st.selectbox(
            "💰 Revenue / Value *", num or all_cols,
            index=(num or all_cols).index(rev_guess)
            if rev_guess in (num or all_cols) else 0,
        )

        grp_guess = guess_col(GROUP_HINTS, all_cols) or (cat[0] if cat else all_cols[0])
        grp_opts  = cat or all_cols
        group_col = st.selectbox(
            "📍 Group / Region *", grp_opts,
            index=grp_opts.index(grp_guess) if grp_guess in grp_opts else 0,
        )

    with col2:
        cat_guess   = guess_col(CATEGORY_HINTS, all_cols)
        cat_options = [c for c in (cat or all_cols) if c != group_col] or all_cols
        category_col = st.selectbox(
            "🏷 Category / Product *", cat_options,
            index=cat_options.index(cat_guess)
            if cat_guess and cat_guess in cat_options else 0,
        )

        time_guess = guess_col(TIME_HINTS, all_cols)
        time_col   = st.selectbox(
            "📅 Time / Period *", all_cols,
            index=all_cols.index(time_guess) if time_guess else 0,
        )

    with col3:
        units_guess   = guess_col(UNITS_HINTS, all_cols)
        units_options = [NONE_LABEL] + [c for c in num if c != revenue_col]
        units_col     = st.selectbox(
            "📦 Units Sold (optional)", units_options,
            index=units_options.index(units_guess)
            if units_guess and units_guess in units_options else 0,
        )

        ret_options   = [NONE_LABEL] + [c for c in num if c not in [revenue_col, units_col]]
        returns_guess = guess_col(RETURNS_HINTS, all_cols)
        returns_col   = st.selectbox(
            "↩️ Returns (optional)", ret_options,
            index=ret_options.index(returns_guess)
            if returns_guess and returns_guess in ret_options else 0,
        )

    return {
        "revenue":  revenue_col,
        "group":    group_col,
        "category": category_col,
        "time":     time_col,
        "units":    units_col   if units_col   != NONE_LABEL else None,
        "returns":  returns_col if returns_col != NONE_LABEL else None,
    }


# ── Insight cards ─────────────────────────────────────────────────────────────

def render_insights(insights: list, df: pd.DataFrame,
                    cols: dict, profile: dict) -> None:
    st.markdown("#### 💡 Insights")

    for i, ins in enumerate(insights):
        itype     = ins.get("type", "pattern")
        severity  = ins.get("severity", "medium")
        sev_icon  = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(severity, "⚪")

        with st.expander(f"{sev_icon} {ins.get('title', 'Insight')}", expanded=(i < 3)):
            left, right = st.columns([1, 1])

            with left:
                st.markdown(
                    f'<span class="insight-label label-{itype}">{itype}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(ins.get("narrative", ""))
                desc = ins.get("chart", {}).get("description", "")
                if desc:
                    st.caption(f"📊 {desc}")

            with right:
                chart_spec = ins.get("chart", {})
                if chart_spec.get("type") and chart_spec["type"] != "none":
                    fig = render_insight_chart(chart_spec, df, cols, profile)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)


# ── Recommendation cards ──────────────────────────────────────────────────────

def render_recommendations(recs: list) -> None:
    st.markdown("#### 🎯 Recommendations")
    priority_colors = {"High": "#e05252", "Medium": "#f0a050", "Low": "#4caf70"}

    for rec in recs:
        pc = priority_colors.get(rec.get("priority", ""), "#888")
        st.markdown(f"""
<div class="rec-card">
  <span style="background:{pc};color:#fff;border-radius:10px;
               padding:2px 10px;font-size:0.72em;font-weight:600;
               text-transform:uppercase">{rec.get('priority','')}</span>
  <b style="margin-left:10px">{rec.get('action','')}</b><br>
  <span style="opacity:0.85">{rec.get('rationale','')}</span><br>
  <span style="opacity:0.6;font-size:0.9em">📏 Watch: {rec.get('metric_to_watch','')}</span>
</div>""", unsafe_allow_html=True)


# ── Q&A box ───────────────────────────────────────────────────────────────────

def render_qa(profile: dict, api_key: str) -> None:
    from claude_client import get_answer

    st.markdown("#### 🔍 Ask a Question")
    query = st.text_input(
        "Ask anything about your data...",
        placeholder="e.g. Why is the West region outperforming?",
    )
    if query and st.button("Ask Claude", use_container_width=True):
        with st.spinner("Thinking..."):
            try:
                answer = get_answer(profile, api_key, query)
                st.markdown(
                    f'<div class="insight-card"><b>💬</b> {answer}</div>',
                    unsafe_allow_html=True,
                )
            except Exception as e:
                st.error(f"Error: {e}")
