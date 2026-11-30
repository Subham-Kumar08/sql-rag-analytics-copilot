"""Streamlit UI for the Natural Language-to-SQL & RAG Analytics Copilot (Demo + Custom Upload)."""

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

st.set_page_config(page_title="SQL + RAG Analytics Copilot", page_icon="📊", layout="wide")

if not DB_PATH.exists():
    with st.spinner("Loading UCI Online Retail DuckDB warehouse..."):
        build_retail_warehouse(db_path=DB_PATH)

st.title("📊 Natural Language-to-SQL & RAG Analytics Copilot")
st.caption(
    "Ask business questions in plain English on the **541K-row UCI Online Retail warehouse** "
    "OR **upload your own CSV / Excel file** — powered by DuckDB, dynamic RAG, and Gemini 2.5 Flash."
)

with st.sidebar:
    st.header("1. Data Source")
    data_mode = st.radio(
        "Choose dataset:",
        ["UCI Online Retail (541K+ real rows)", "Upload Your Own CSV / Excel"],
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
        uploaded = st.file_uploader("Upload a .csv or .xlsx file", type=["csv", "xlsx"])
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
            st.success(f"Loaded `{custom_table}` ({st.session_state['upload_rows']:,} rows)")

        # Upload History section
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
    st.header("2. AI Configuration")
    api_key_input = st.text_input(
        "Gemini API Key (optional for demo)",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Add a free Gemini API key for flexible natural-language SQL on any uploaded schema.",
    )
    top_k = st.slider("RAG Top-K Retrieved Docs", min_value=2, max_value=10, value=6)

    st.divider()
    st.subheader("Active Warehouse Tables")
    con = duckdb.connect(str(active_db_path), read_only=True)
    for (tbl,) in con.execute("SHOW TABLES").fetchall():
        cnt = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        st.write(f"• **{tbl}**: {cnt:,} rows")
    con.close()

if data_mode == "Upload Your Own CSV / Excel" and custom_table is None:
    st.info("Upload a `.csv` or `.xlsx` file in the left sidebar to auto-index its schema and query it in plain English.")
    st.stop()

if custom_table is not None:
    with st.expander(f"Auto-Detected Schema & Preview for `{custom_table}`", expanded=False):
        st.dataframe(st.session_state["upload_preview"], use_container_width=True)
        st.write("**Cleaned SQL Columns:**", ", ".join(f"`{c}`" for c in st.session_state["upload_cols"]))

    cols = st.session_state["upload_cols"]
    num_hint = next((c for c in cols if any(k in c for k in ("amount", "price", "rev", "sales", "total", "score", "qty", "count"))), cols[-1])
    cat_hint = cols[0]
    sample_questions = [
        f"Summarize {num_hint} by {cat_hint}",
        f"Show top rows of {custom_table} preview",
        f"What is the total and average {num_hint} across {cat_hint}?",
    ]
else:
    sample_questions = [
        "What is the monthly net revenue trend?",
        "Which countries generate the most net revenue and highest AOV?",
        "Which countries have the highest cancellation rate?",
        "What are the top 10 best selling products by net revenue?",
        "What is the repeat customer rate and average customer LTV?",
        "Compare guest checkouts vs registered customer orders",
        "What are the peak ordering hours of the day?",
    ]

selected_sample = st.selectbox("Try a sample question:", ["(Custom question)"] + sample_questions)
question = st.text_input(
    "Ask a question about your data:",
    value="" if selected_sample == "(Custom question)" else selected_sample,
    placeholder="e.g., Show top 10 records or summarize totals by category",
)

if st.button("Run Analysis", type="primary") and question.strip():
    copilot = SQLRAGCopilot(
        db_path=active_db_path,
        api_key=api_key_input.strip() or None,
        docs=custom_docs,
        custom_table=custom_table,
    )
    with st.spinner("Retrieving schema/KPI context, generating SQL, and querying DuckDB..."):
        result = copilot.ask(question.strip(), top_k=min(top_k, len(copilot.retriever.docs)))

    col1, col2, col3 = st.columns(3)
    col1.metric("Status", "Success" if result.success else "Failed")
    col2.metric("Mode", "Gemini 2.5 Flash" if result.mode == "gemini" else "Offline Fallback")
    col3.metric("Latency", f"{result.latency_sec}s")

    if not result.success:
        st.error(f"Error: {result.error}")
        st.code(result.sql, language="sql")
    else:
        st.subheader("Executive Summary")
        st.info(result.summary)

        left, right = st.columns([3, 2])
        with left:
            st.subheader("Generated DuckDB SQL")
            st.code(result.sql, language="sql")
        with right:
            st.subheader("RAG Context Retrieved")
            for doc in result.retrieved_docs:
                st.write(f"- **[{doc['type'].upper()}]** {doc['title']} *(sim: {doc['score']})*")

        df = result.df
        if df is not None and not df.empty:
            st.subheader("Query Results")
            st.dataframe(df, use_container_width=True)

            num_cols = df.select_dtypes(include="number").columns.tolist()
            non_num_cols = [c for c in df.columns if c not in num_cols]
            if len(non_num_cols) >= 1 and len(num_cols) >= 1 and len(df) > 1:
                x_col = non_num_cols[0]
                y_col = num_cols[0]
                if "date" in x_col.lower() or "month" in x_col.lower():
                    fig = px.line(df, x=x_col, y=y_col, markers=True, title=f"{y_col} by {x_col}")
                else:
                    fig = px.bar(df, x=x_col, y=y_col, title=f"{y_col} by {x_col}")
                st.plotly_chart(fig, use_container_width=True)
            elif len(num_cols) >= 2 and len(df) > 1 and "hour" in df.columns[0].lower():
                fig = px.bar(df, x=df.columns[0], y=df.columns[1], title=f"{df.columns[1]} by {df.columns[0]}")
                st.plotly_chart(fig, use_container_width=True)
