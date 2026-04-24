"""
app.py
------
Main Streamlit entrypoint — thin orchestration only.
All logic lives in the modules below:

  utils.py         — column detection, file loading
  profiler.py      — data profile builder + anomaly detection
  claude_client.py — Anthropic API calls
  charts.py        — all Plotly chart builders
  ui_components.py — reusable Streamlit UI blocks
"""

import json
import time
import streamlit as st

from utils import load_file
from profiler import build_data_profile
from claude_client import get_analysis
from charts import (tab_trend, tab_breakdown, tab_heatmap,
                    tab_period_change, tab_growth_bubble)
from ui_components import (inject_styles, render_kpis, render_column_mapper,
                            render_insights, render_recommendations, render_qa)


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Data-to-Insight Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "Data-to-Insight Agent — AI-powered business intelligence for any dataset."
    }
)
inject_styles()


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    api_key = st.text_input(
        "Anthropic API Key",
        type="password",
        placeholder="sk-ant-...",
        help="Get yours at console.anthropic.com → API Keys"
    )

    if api_key and not api_key.startswith("sk-ant-"):
        st.warning("⚠️ Key format looks wrong — should start with `sk-ant-`")

    st.markdown("---")
    st.markdown("**Anomaly detection**")
    anomaly_method = st.radio(
        "Method",
        ["zscore", "isolation_forest", "both"],
        captions=["Fast · statistical", "ML-based · sklearn", "Run both"],
        key="anomaly_method",
    )

    st.markdown("---")
    st.caption("Works with any CSV or Excel — no fixed column format required.")

    try:
        with open("retail_sales_data.csv", "rb") as f:
            st.download_button(
                "📥 Download Sample Dataset",
                f,
                file_name="retail_sales_data.csv",
                mime="text/csv",
                help="26 weeks · 5 regions · 5 categories · 650 rows"
            )
    except FileNotFoundError:
        pass


# ── Header ────────────────────────────────────────────────────────────────────

st.title("📊 Data-to-Insight Agent")
st.caption("Upload any CSV or Excel → explore interactively → let Claude surface what matters")


# ── File upload ───────────────────────────────────────────────────────────────

uploaded = st.file_uploader(
    "Upload your data file (CSV or Excel)",
    type=["csv", "xlsx", "xls"],
    help="Any structure — you'll map your columns after upload"
)

if not uploaded:
    st.info("👆 Upload a CSV or Excel file to get started, or download the sample dataset from the sidebar.")
    st.stop()


# ── Load ──────────────────────────────────────────────────────────────────────

try:
    df = load_file(uploaded)
except Exception as e:
    st.error(f"**Could not read file.** Make sure it is a valid CSV or Excel file.\n\nDetail: `{e}`")
    st.stop()

if df.empty:
    st.error("The uploaded file appears to be empty.")
    st.stop()

if len(df.columns) < 3:
    st.error("File needs at least 3 columns (time, group, and a numeric metric).")
    st.stop()

st.success(f"✅ Loaded **{len(df):,} rows × {len(df.columns)} columns** — {', '.join(df.columns)}")

with st.expander("📋 Data Preview", expanded=False):
    st.dataframe(df.head(20), use_container_width=True)


# ── Column mapping ────────────────────────────────────────────────────────────

cols_map = render_column_mapper(df)


# ── KPIs ──────────────────────────────────────────────────────────────────────

try:
    render_kpis(df, cols_map)
except Exception as e:
    st.warning(f"KPI display skipped: {e}")


# ── Interactive charts ────────────────────────────────────────────────────────

st.markdown("### 🔭 Explore Your Data")
st.caption("Filter, zoom, hover, click legends — no API key needed for this section.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Trend",
    "📊 Breakdown",
    "🗺 Heatmap",
    "📉 Period Change",
    "🔵 Growth vs Size",
])

with tab1:
    try:  tab_trend(df, cols_map)
    except Exception as e: st.warning(f"Chart error: {e}")

with tab2:
    try:  tab_breakdown(df, cols_map)
    except Exception as e: st.warning(f"Chart error: {e}")

with tab3:
    try:  tab_heatmap(df, cols_map)
    except Exception as e: st.warning(f"Chart error: {e}")

with tab4:
    try:  tab_period_change(df, cols_map)
    except Exception as e: st.warning(f"Chart error: {e}")

with tab5:
    try:  tab_growth_bubble(df, cols_map)
    except Exception as e: st.warning(f"Chart error: {e}")


# ── AI Analysis ───────────────────────────────────────────────────────────────

st.markdown("### 🤖 Intelligent Analysis")

if not api_key:
    st.warning("Enter your Anthropic API key in the sidebar to generate AI insights.")
    st.stop()

if st.button("✨ Analyse with Claude", type="primary", use_container_width=True):
    with st.spinner("Building data profile and running analysis…"):

        # Step 1 — build profile (pure Python, no API call)
        try:
            profile = build_data_profile(df, cols_map, anomaly_method=anomaly_method)
        except Exception as e:
            st.error(f"**Failed to build data profile.** Try adjusting your column mappings.\n\nDetail: `{e}`")
            st.stop()

        # Step 2 — call Claude with retry
        result = None
        last_error = None

        for attempt in range(1, 3):          # up to 2 attempts
            try:
                result = get_analysis(profile, api_key)
                break                        # success — exit retry loop
            except json.JSONDecodeError:
                last_error = "Claude returned an unexpected format."
                if attempt < 2:
                    time.sleep(1)
            except Exception as e:
                last_error = str(e)
                if "authentication" in str(e).lower() or "api_key" in str(e).lower():
                    st.error("**Invalid API key.** Check the key in the sidebar.")
                    st.stop()
                if attempt < 2:
                    time.sleep(2)

        if result is None:
            st.error(f"**Analysis failed after 2 attempts.** {last_error}\n\nPlease try again — this is usually a temporary API issue.")
            st.stop()

        st.session_state["analysis"] = result
        st.session_state["profile"]  = profile
        st.session_state["cols_map"] = cols_map

if "analysis" not in st.session_state:
    st.stop()

result   = st.session_state["analysis"]
profile  = st.session_state["profile"]
cols_map = st.session_state.get("cols_map", cols_map)

# Executive summary
st.markdown(
    f'<div class="exec-box">📋 <b>Executive Summary</b><br><br>'
    f'{result.get("executive_summary", "")}</div>',
    unsafe_allow_html=True,
)

render_insights(result.get("insights", []), df, cols_map, profile)
render_recommendations(result.get("recommendations", []))
render_qa(profile, api_key)
