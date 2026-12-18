"""
app.py
------
Automated Data Quality Analysis, Dynamic Dashboard Generation, and
Natural Language Data Querying - powered by pandas + Google Gemini.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from modules.dashboard_generator import get_schema_summary, render_chart, suggest_charts
from modules.data_quality import compute_metrics, get_ai_summary
from modules.gemini_client import AVAILABLE_MODELS, DEFAULT_MODEL, GeminiClient, GeminiError, resolve_api_key
from modules.nl_query import ask_nl_query

load_dotenv()  # picks up GOOGLE_API_KEY from a local .env file if present

st.set_page_config(page_title="AI Data Quality & Insights Studio", page_icon="\U0001F4CA", layout="wide")


# --------------------------------------------------------------------------- #
# Sidebar - API key / model configuration
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("\u2699\ufe0f Configuration")
    sidebar_key = st.text_input(
        "Google Gemini API key",
        type="password",
        placeholder="Leave blank to use .env / secrets.toml",
        help="Get a free key at https://aistudio.google.com/apikey",
    )
    model_name = st.selectbox("Model", AVAILABLE_MODELS, index=AVAILABLE_MODELS.index(DEFAULT_MODEL))
    st.caption(
        "Uses the current `google-genai` SDK. `gemini-flash-latest` is Google's "
        "auto-updating free-tier alias - the older `gemini-1.5-flash` model and "
        "`google-generativeai` SDK have both been fully retired."
    )

    api_key = resolve_api_key(sidebar_key)
    if api_key:
        st.success("API key configured.")
    else:
        st.warning("No API key found. AI features (summaries, chart suggestions, NL query) will be disabled.")

    st.divider()
    st.caption("Built with Streamlit, Pandas, Plotly, and the Gemini API.")


def get_client() -> GeminiClient | None:
    if not api_key:
        return None
    try:
        return GeminiClient(api_key=api_key, model=model_name)
    except GeminiError:
        return None


client = get_client()


# --------------------------------------------------------------------------- #
# Upload section
# --------------------------------------------------------------------------- #
st.title("\U0001F4CA AI Data Quality & Insights Studio")
st.write("Upload a CSV or Excel file to get an automated quality audit, an AI-generated dashboard, "
         "and a natural-language chat interface over your data.")

uploaded_file = st.file_uploader("Upload a .csv or .xlsx file", type=["csv", "xlsx"])

if uploaded_file is not None:
    try:
        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        st.session_state["df"] = df
        st.session_state["file_name"] = uploaded_file.name
    except Exception as exc:
        st.error(f"Could not read file: {exc}")

df: pd.DataFrame | None = st.session_state.get("df")

if df is None:
    st.info("Upload a file above to get started.")
    st.stop()

st.success(f"Loaded **{st.session_state.get('file_name')}** \u2014 {df.shape[0]:,} rows \u00d7 {df.shape[1]} columns")
with st.expander("Preview data"):
    st.dataframe(df.head(20), use_container_width=True)


tab_quality, tab_dashboard, tab_query = st.tabs(
    ["\U0001F9EA Data Quality Analysis", "\U0001F4C8 Auto Dashboard", "\U0001F4AC Ask Your Data"]
)


# --------------------------------------------------------------------------- #
# TAB 1: Data Quality Analysis
# --------------------------------------------------------------------------- #
with tab_quality:
    st.subheader("Automated Data Quality Analysis")
    run_dq = st.button("Run Analysis", type="primary", key="run_dq")

    if run_dq or "dq_report" in st.session_state:
        if run_dq:
            with st.spinner("Running programmatic quality checks..."):
                st.session_state["dq_report"] = compute_metrics(df)
            st.session_state.pop("dq_summary", None)  # invalidate stale AI summary

        report = st.session_state["dq_report"]

        score = report.score
        score_color = "#2ecc71" if score >= 80 else "#f1c40f" if score >= 50 else "#e74c3c"
        st.markdown(
            f"""
            <div style="padding:24px;border-radius:12px;background:{score_color}22;
                        border:2px solid {score_color};text-align:center;margin-bottom:20px;">
                <div style="font-size:16px;color:#555;letter-spacing:1px;">DATA QUALITY SCORE</div>
                <div style="font-size:56px;font-weight:800;color:{score_color};">{score}/100</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Rows", f"{report.n_rows:,}")
        m2.metric("Columns", report.n_cols)
        m3.metric("Missing %", f"{report.missing_pct_overall}%")
        m4.metric("Duplicate Rows", f"{report.duplicate_rows} ({report.duplicate_pct}%)")
        m5.metric("Outlier Values", report.outliers_total)
        m6.metric("Inconsistent Categorical Cols", len(report.inconsistent_categoricals))

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Invalid emails by column**")
            st.write(report.invalid_emails or "None detected")
            st.markdown("**Invalid / unparseable dates by column**")
            st.write(report.invalid_dates or "None detected")
        with col_b:
            st.markdown("**Numeric outliers by column (IQR method)**")
            st.write(report.outliers or "None detected")
            st.markdown("**Inconsistent categorical formatting**")
            st.write(report.inconsistent_categoricals or "None detected")

        st.markdown("---")
        st.markdown("### \U0001F916 AI Insights & Recommendations")
        if client is None:
            st.warning("Add a Gemini API key in the sidebar to generate an AI executive summary.")
        else:
            if "dq_summary" not in st.session_state:
                with st.spinner("Asking Gemini for an executive summary..."):
                    st.session_state["dq_summary"] = get_ai_summary(client, report)
            st.markdown(st.session_state["dq_summary"])
    else:
        st.info("Click **Run Analysis** to compute data quality metrics.")


# --------------------------------------------------------------------------- #
# TAB 2: Auto-Generated Dynamic Dashboard
# --------------------------------------------------------------------------- #
with tab_dashboard:
    st.subheader("Auto-Generated Dynamic Dashboard")
    gen_dash = st.button("Generate Dashboard", type="primary", key="gen_dash", disabled=client is None)
    if client is None:
        st.warning("Add a Gemini API key in the sidebar to auto-generate a dashboard.")

    if gen_dash:
        with st.spinner("Analyzing schema and asking Gemini for chart recommendations..."):
            schema = get_schema_summary(df)
            st.session_state["dashboard_config"] = suggest_charts(client, schema)

    dashboard_config = st.session_state.get("dashboard_config")
    if dashboard_config:
        badge = "\U0001F916 AI-generated" if dashboard_config.get("ai_generated") else "\u26A0\ufe0f Fallback (AI unavailable)"
        st.caption(f"Detected domain: **{dashboard_config['domain']}**  \u2014  {badge}")

        charts = dashboard_config["charts"]
        cols = st.columns(2)
        for i, chart_cfg in enumerate(charts):
            fig = render_chart(df, chart_cfg)
            with cols[i % 2]:
                if fig is not None:
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning(f"Could not render chart: {chart_cfg.title}")
    else:
        st.info("Click **Generate Dashboard** to auto-detect your data's domain and build charts.")


# --------------------------------------------------------------------------- #
# TAB 3: Natural Language Data Querying
# --------------------------------------------------------------------------- #
with tab_query:
    st.subheader("Ask Your Data")
    if client is None:
        st.warning("Add a Gemini API key in the sidebar to ask questions about your data.")

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    def _render_outcome(outcome) -> None:
        if not outcome.success:
            st.error(outcome.error or "Something went wrong.")
            if outcome.code:
                with st.expander("Generated code"):
                    st.code(outcome.code, language="python")
            return

        result = outcome.result
        if isinstance(result, pd.DataFrame):
            st.dataframe(result, use_container_width=True)
        elif isinstance(result, pd.Series):
            st.dataframe(result.to_frame(name="value"), use_container_width=True)
        elif isinstance(result, (int, float)):
            st.markdown(f"### {result:,.2f}" if isinstance(result, float) else f"### {result:,}")
        else:
            st.markdown(f"### {result}")

        with st.expander("Generated pandas code"):
            st.code(outcome.code, language="python")

    chat_container = st.container()
    with chat_container:
        for turn in st.session_state["chat_history"]:
            with st.chat_message("user"):
                st.write(turn["question"])
            with st.chat_message("assistant"):
                _render_outcome(turn["outcome"])

    question = st.chat_input("e.g. Which product generated the highest revenue?", disabled=client is None)
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                outcome = ask_nl_query(client, df, question)
            _render_outcome(outcome)
        st.session_state["chat_history"].append({"question": question, "outcome": outcome})
