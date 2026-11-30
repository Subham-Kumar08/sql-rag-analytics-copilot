"""Streamlit UI for the Natural Language-to-SQL & RAG Analytics Copilot (User-Friendly Edition)."""

from __future__ import annotations

from datetime import datetime
import json
import os
import tempfile
import uuid
from pathlib import Path
import duckdb
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src.copilot import SQLRAGCopilot
from src.data_pipeline import DB_PATH, build_retail_warehouse, load_uploaded_file_to_duckdb
from src.rag_retriever import build_docs_from_duckdb

load_dotenv()

st.set_page_config(
    page_title="Talk to Your Data — SQL & AI Copilot",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 14px 16px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if not DB_PATH.exists():
    with st.spinner("Preparing the 541K-row UCI Online Retail database..."):
        build_retail_warehouse(db_path=DB_PATH)

with st.sidebar:
    st.header("1. Choose Your Data")
    data_mode = st.radio(
        "Data source:",
        ["Demo: UCI Online Retail (541K+ rows)", "Upload Your Own CSV / Excel"],
    )

    active_db_path = DB_PATH
    custom_docs = None
    custom_table = None

    history_dir = Path(tempfile.gettempdir()) / "sql_rag_uploads"
    history_file = history_dir / "upload_history.json"

    def _load_history() -> list[dict]:
        if not history_file.exists():
            return []
        try:
            items = json.loads(history_file.read_text())
            return [h for h in items if Path(h["db_path"]).exists()]
        except Exception:
            return []

    def _save_history(items: list[dict]) -> None:
        history_dir.mkdir(parents=True, exist_ok=True)
        history_file.write_text(json.dumps(items[:15], indent=2))

    if data_mode == "Upload Your Own CSV / Excel":
        uploaded = st.file_uploader("Drop a .csv or .xlsx file here", type=["csv", "xlsx"])
        if uploaded is not None:
            file_sig = f"{uploaded.name}:{uploaded.size}"
            if st.session_state.get("upload_sig") != file_sig:
                try:
                    session_db = history_dir / f"{uuid.uuid4().hex}.duckdb"
                    tbl_name, uploaded_df = load_uploaded_file_to_duckdb(
                        uploaded.getvalue(), uploaded.name, session_db
                    )
                    st.session_state["upload_sig"] = file_sig
                    st.session_state["upload_db"] = str(session_db)
                    st.session_state["upload_table"] = tbl_name
                    st.session_state["upload_preview"] = uploaded_df.head(5)
                    st.session_state["upload_cols"] = list(uploaded_df.columns)
                    st.session_state["upload_rows"] = len(uploaded_df)
                    st.session_state["upload_docs"] = build_docs_from_duckdb(session_db)

                    hist = [h for h in _load_history() if h["filename"] != uploaded.name]
                    hist.insert(
                        0,
                        {
                            "filename": uploaded.name,
                            "table_name": tbl_name,
                            "rows": len(uploaded_df),
                            "cols": list(uploaded_df.columns),
                            "db_path": str(session_db),
                            "uploaded_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        },
                    )
                    _save_history(hist)
                except Exception as exc:
                    st.error(f"Could not load uploaded file: {exc}")

        if st.session_state.get("upload_db") and Path(st.session_state["upload_db"]).exists():
            active_db_path = Path(st.session_state["upload_db"])
            custom_table = st.session_state["upload_table"]
            custom_docs = st.session_state["upload_docs"]
            st.success(f"Ready: `{custom_table}` ({st.session_state['upload_rows']:,} rows)")

        history_items = _load_history()
        with st.expander(f"📜 Upload History ({len(history_items)})", expanded=len(history_items) > 0):
            if not history_items:
                st.caption("No uploaded files yet.")
            else:
                for idx, item in enumerate(history_items):
                    h_col1, h_col2 = st.columns([3, 1])
                    h_col1.caption(f"**{item['filename']}**\n{item['rows']:,} rows • {item['uploaded_at']}")
                    if h_col2.button("Open", key=f"hist_open_{idx}"):
                        db_p = Path(item["db_path"])
                        con_h = duckdb.connect(str(db_p), read_only=True)
                        prev_df = con_h.execute(f"SELECT * FROM {item['table_name']} LIMIT 5").fetchdf()
                        con_h.close()
                        st.session_state["upload_sig"] = f"hist:{item['db_path']}"
                        st.session_state["upload_db"] = item["db_path"]
                        st.session_state["upload_table"] = item["table_name"]
                        st.session_state["upload_preview"] = prev_df
                        st.session_state["upload_cols"] = item["cols"]
                        st.session_state["upload_rows"] = item["rows"]
                        st.session_state["upload_docs"] = build_docs_from_duckdb(db_p)
                        st.rerun()
                if st.button("Clear History", key="clear_sql_hist"):
                    _save_history([])
                    st.rerun()

    st.divider()
    st.header("2. AI Settings (Optional)")
    api_key_input = st.text_input(
        "Gemini API Key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Works out of the box without a key! Add a free Gemini key for unlimited custom questions.",
    )
    st.caption(
        "Status: **Live AI (Gemini 2.5 Flash)**"
        if api_key_input.strip()
        else "Status: **Built-in Demo Mode** (no API key needed)"
    )
    top_k = st.slider("Context Depth (Top-K Rules)", min_value=2, max_value=10, value=6)

st.title("📊 Talk to Your Data — Analytics Copilot")
st.caption("Ask questions in plain English and get instant answers, charts, and verified SQL — no coding required.")

if data_mode == "Upload Your Own CSV / Excel" and custom_table is None:
    st.info("👈 Upload a `.csv` or `.xlsx` file in the left sidebar (or open one from **Upload History**) to start asking questions.")
    st.stop()

# Instant Dataset Overview KPI Cards so users immediately understand the data
con = duckdb.connect(str(active_db_path), read_only=True)
if custom_table is None:
    stats_row = con.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM customers) AS cust_cnt,
            (SELECT COUNT(*) FROM products) AS prod_cnt,
            (SELECT COUNT(DISTINCT invoice_no) FROM orders WHERE is_cancelled = FALSE) AS ord_cnt,
            (SELECT ROUND(SUM(oi.line_revenue), 0) FROM order_items oi JOIN orders o ON oi.invoice_no = o.invoice_no WHERE o.is_cancelled = FALSE) AS net_rev
        """
    ).fetchone()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Net Revenue (Completed)", f"£{stats_row[3]:,.0f}")
    k2.metric("Completed Orders", f"{stats_row[2]:,}")
    k3.metric("Identified Customers", f"{stats_row[0]:,}")
    k4.metric("Unique Products (SKUs)", f"{stats_row[1]:,}")
else:
    desc_rows = con.execute(f"DESCRIBE {custom_table}").fetchall()
    num_cnt = sum(1 for _, t, *_ in desc_rows if any(k in str(t).upper() for k in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "BIGINT")))
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Active Table", custom_table)
    k2.metric("Total Rows", f"{st.session_state['upload_rows']:,}")
    k3.metric("Total Columns", f"{len(desc_rows)}")
    k4.metric("Numeric Metrics", f"{num_cnt}")

    with st.expander("Preview Uploaded Data & Auto-Cleaned Columns", expanded=True):
        st.dataframe(st.session_state["upload_preview"], use_container_width=True)
        st.caption("**Available Columns:** " + ", ".join(f"`{c}`" for c in st.session_state["upload_cols"]))
con.close()

st.divider()

# One-click Quick Questions (much friendlier than an empty box)
st.subheader("Ask a Question")
if custom_table is None:
    quick_buttons = [
        ("📈 Monthly Revenue Trend", "What is the monthly net revenue trend?"),
        ("🌍 Top Countries & AOV", "Which countries generate the most net revenue and highest AOV?"),
        ("📦 Top 10 Products", "What are the top 10 best selling products by net revenue?"),
        ("🔄 Repeat Rate & LTV", "What is the repeat customer rate and average customer LTV?"),
        ("❌ Cancellation Rate", "Which countries have the highest cancellation rate?"),
        ("⏰ Peak Ordering Hours", "What are the peak ordering hours of the day?"),
    ]
else:
    cols = st.session_state["upload_cols"]
    num_hint = next((c for c in cols if any(k in c for k in ("amount", "price", "rev", "sales", "total", "score", "qty", "count"))), cols[-1])
    cat_hint = cols[0]
    quick_buttons = [
        (f"📊 Summarize {num_hint} by {cat_hint}", f"Summarize {num_hint} by {cat_hint}"),
        ("👀 Preview First 20 Rows", f"Show top rows of {custom_table} preview"),
        (f"📈 Totals & Averages", f"What is the total and average {num_hint} across {cat_hint}?"),
    ]

btn_cols = st.columns(min(len(quick_buttons), 3))
for idx, (label, q_text) in enumerate(quick_buttons):
    if btn_cols[idx % 3].button(label, key=f"quick_btn_{idx}", use_container_width=True):
        st.session_state["selected_question"] = q_text
        st.session_state["auto_run_question"] = True

with st.form("ask_form", clear_on_submit=False):
    question_input = st.text_input(
        "Or type your own question in plain English:",
        value=st.session_state.get("selected_question", quick_buttons[0][1]),
        placeholder="e.g., Which countries have the highest cancellation rate?",
    )
    submitted = st.form_submit_button("Get Answer", type="primary")

should_run = submitted or st.session_state.pop("auto_run_question", False)
active_question = question_input.strip()

if should_run and active_question:
    st.session_state["selected_question"] = active_question
    copilot = SQLRAGCopilot(
        db_path=active_db_path,
        api_key=api_key_input.strip() or None,
        docs=custom_docs,
        custom_table=custom_table,
    )
    with st.spinner("Analyzing your data..."):
        result = copilot.ask(active_question, top_k=min(top_k, len(copilot.retriever.docs)))

    if not result.success:
        st.error(f"Could not answer that query: {result.error}")
        with st.expander("See generated SQL"):
            st.code(result.sql, language="sql")
    else:
        tab_ans, tab_tech = st.tabs(["💡 Answer, Chart & Data", "🔍 How It Worked (SQL & Rules)"])

        with tab_ans:
            st.success(result.summary)
            df = result.df
            if df is not None and not df.empty:
                num_cols = df.select_dtypes(include="number").columns.tolist()
                non_num_cols = [c for c in df.columns if c not in num_cols]
                if len(non_num_cols) >= 1 and len(num_cols) >= 1 and len(df) > 1:
                    x_col, y_col = non_num_cols[0], num_cols[0]
                    if "date" in x_col.lower() or "month" in x_col.lower():
                        fig = px.line(df, x=x_col, y=y_col, markers=True, title=f"{y_col} by {x_col}")
                    else:
                        fig = px.bar(df, x=x_col, y=y_col, title=f"{y_col} by {x_col}")
                    st.plotly_chart(fig, use_container_width=True)
                elif len(num_cols) >= 2 and len(df) > 1 and "hour" in df.columns[0].lower():
                    fig = px.bar(df, x=df.columns[0], y=df.columns[1], title=f"{df.columns[1]} by {df.columns[0]}")
                    st.plotly_chart(fig, use_container_width=True)

                st.dataframe(df, use_container_width=True)
                st.download_button(
                    "Download Results (CSV)",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name="query_results.csv",
                    mime="text/csv",
                )

        with tab_tech:
            m1, m2 = st.columns(2)
            m1.metric("Engine Mode", "Gemini 2.5 Flash" if result.mode == "gemini" else "Built-in Demo Mode")
            m2.metric("Response Time", f"{result.latency_sec}s")
            st.subheader("Validated Read-Only SQL")
            st.code(result.sql, language="sql")
            st.subheader("Knowledge & KPI Rules Matched (RAG)")
            for doc in result.retrieved_docs:
                st.write(f"• **{doc['title']}** *(type: {doc['type']}, relevance: {doc['score']})*")
