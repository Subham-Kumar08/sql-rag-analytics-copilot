"""Text-to-SQL + RAG Analytics Copilot with Self-Correction and Offline Demo Fallback."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import pandas as pd

from src.data_pipeline import DB_PATH
from src.rag_retriever import KnowledgeDoc, RAGRetriever
from src.sql_validator import clean_sql, connect_read_only, execute_safe_sql


@dataclass
class CopilotResult:
    question: str
    sql: str
    success: bool
    df: Optional[pd.DataFrame]
    summary: str
    retrieved_docs: List[dict]
    latency_sec: float
    mode: str  # "gemini" | "offline_fallback"
    error: Optional[str] = None


OFFLINE_TEMPLATES = [
    (
        ("monthly", "trend", "month", "volume"),
        "SELECT DATE_TRUNC('month', o.invoice_date) AS month, "
        "ROUND(SUM(oi.line_revenue), 2) AS net_revenue, "
        "COUNT(DISTINCT o.invoice_no) AS total_orders "
        "FROM orders o JOIN order_items oi ON o.invoice_no = oi.invoice_no "
        "WHERE o.is_cancelled = FALSE "
        "GROUP BY 1 ORDER BY 1;",
    ),
    (
        ("country", "countries", "uk", "international", "region"),
        "SELECT o.country, "
        "ROUND(SUM(oi.line_revenue), 2) AS net_revenue, "
        "COUNT(DISTINCT o.invoice_no) AS total_orders, "
        "ROUND(SUM(oi.line_revenue) / NULLIF(COUNT(DISTINCT o.invoice_no), 0), 2) AS aov "
        "FROM orders o JOIN order_items oi ON o.invoice_no = oi.invoice_no "
        "WHERE o.is_cancelled = FALSE "
        "GROUP BY 1 ORDER BY net_revenue DESC LIMIT 10;",
    ),
    (
        ("outside uk", "outside the uk", "excluding uk", "non-uk", "international", "outside"),
        "SELECT o.country, "
        "ROUND(SUM(oi.line_revenue), 2) AS net_revenue, "
        "COUNT(DISTINCT o.invoice_no) AS total_orders "
        "FROM orders o JOIN order_items oi ON o.invoice_no = oi.invoice_no "
        "WHERE o.is_cancelled = FALSE AND o.country <> 'United Kingdom' "
        "GROUP BY 1 ORDER BY net_revenue DESC LIMIT 10;",
    ),
    (
        ("cancel", "cancelled", "cancellation", "return"),
        "SELECT o.country, "
        "COUNT(DISTINCT o.invoice_no) AS total_orders, "
        "COUNT(DISTINCT CASE WHEN o.is_cancelled THEN o.invoice_no END) AS cancelled_orders, "
        "ROUND(100.0 * COUNT(DISTINCT CASE WHEN o.is_cancelled THEN o.invoice_no END) / NULLIF(COUNT(DISTINCT o.invoice_no), 0), 2) AS cancel_rate_pct, "
        "ROUND(ABS(SUM(CASE WHEN o.is_cancelled THEN oi.line_revenue ELSE 0 END)), 2) AS cancelled_value_gbp "
        "FROM orders o JOIN order_items oi ON o.invoice_no = oi.invoice_no "
        "GROUP BY 1 HAVING COUNT(DISTINCT o.invoice_no) >= 20 "
        "ORDER BY cancel_rate_pct DESC, o.country LIMIT 10;",
    ),
    (
        ("product", "sku", "selling", "item"),
        "SELECT p.stock_code, p.description, "
        "SUM(oi.quantity) AS units_sold, "
        "ROUND(SUM(oi.line_revenue), 2) AS net_revenue "
        "FROM order_items oi JOIN orders o ON oi.invoice_no = o.invoice_no "
        "JOIN products p ON oi.stock_code = p.stock_code "
        "WHERE o.is_cancelled = FALSE "
        "GROUP BY 1, 2 ORDER BY net_revenue DESC LIMIT 10;",
    ),
    (
        ("repeat", "ltv", "lifetime", "retention", "buyer"),
        "WITH cust_orders AS ("
        "SELECT o.customer_id, COUNT(DISTINCT o.invoice_no) AS order_cnt, "
        "ROUND(SUM(oi.line_revenue), 2) AS ltv "
        "FROM orders o JOIN order_items oi ON o.invoice_no = oi.invoice_no "
        "WHERE o.customer_id IS NOT NULL AND o.is_cancelled = FALSE GROUP BY 1"
        ") SELECT COUNT(*) AS total_identified_customers, "
        "SUM(CASE WHEN order_cnt >= 2 THEN 1 ELSE 0 END) AS repeat_customers, "
        "ROUND(100.0 * SUM(CASE WHEN order_cnt >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS repeat_rate_pct, "
        "ROUND(AVG(ltv), 2) AS avg_ltv_gbp FROM cust_orders;",
    ),
    (
        ("top customer", "vip", "highest spending", "top spending", "spending", "biggest customer"),
        "SELECT o.customer_id, c.country, "
        "COUNT(DISTINCT o.invoice_no) AS total_orders, "
        "ROUND(SUM(oi.line_revenue), 2) AS total_spend_gbp "
        "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
        "JOIN order_items oi ON o.invoice_no = oi.invoice_no "
        "WHERE o.is_cancelled = FALSE "
        "GROUP BY 1, 2 ORDER BY total_spend_gbp DESC LIMIT 10;",
    ),
    (
        ("guest", "anonymous", "registered"),
        "SELECT o.is_guest, "
        "COUNT(DISTINCT o.invoice_no) AS total_orders, "
        "ROUND(SUM(oi.line_revenue), 2) AS net_revenue, "
        "ROUND(SUM(oi.line_revenue) / NULLIF(COUNT(DISTINCT o.invoice_no), 0), 2) AS aov "
        "FROM orders o JOIN order_items oi ON o.invoice_no = oi.invoice_no "
        "WHERE o.is_cancelled = FALSE GROUP BY 1 ORDER BY net_revenue DESC;",
    ),
    (
        ("hour", "day", "weekday", "peak", "time"),
        "SELECT EXTRACT(HOUR FROM o.invoice_date) AS order_hour, "
        "COUNT(DISTINCT o.invoice_no) AS total_orders, "
        "ROUND(SUM(oi.line_revenue), 2) AS net_revenue "
        "FROM orders o JOIN order_items oi ON o.invoice_no = oi.invoice_no "
        "WHERE o.is_cancelled = FALSE "
        "GROUP BY 1 ORDER BY 1;",
    ),
    (
        ("aov", "average order", "basket", "total net revenue", "completed"),
        "SELECT ROUND(SUM(oi.line_revenue), 2) AS total_net_revenue_gbp, "
        "COUNT(DISTINCT o.invoice_no) AS completed_orders, "
        "ROUND(SUM(oi.line_revenue) / NULLIF(COUNT(DISTINCT o.invoice_no), 0), 2) AS overall_aov_gbp "
        "FROM orders o JOIN order_items oi ON o.invoice_no = oi.invoice_no "
        "WHERE o.is_cancelled = FALSE;",
    ),
]


class SQLRAGCopilot:
    """End-to-end Text-to-SQL Copilot backed by RAG and DuckDB."""

    def __init__(
        self,
        db_path: Path = DB_PATH,
        api_key: Optional[str] = None,
        docs: Optional[List[KnowledgeDoc]] = None,
        custom_table: Optional[str] = None,
    ) -> None:
        self.db_path = db_path
        self.custom_table = custom_table
        self.retriever = RAGRetriever(docs=docs)
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
        self.client = None
        if self.api_key:
            from google import genai

            self.client = genai.Client(api_key=self.api_key)

    def _generate_sql_gemini(self, question: str, context: str, prev_error: str | None = None) -> str:
        prompt = (
            "You are a senior Data Analyst writing DuckDB SQL queries.\n"
            "Rules:\n"
            "1. Output ONLY a single valid DuckDB SELECT (or WITH ... SELECT) query. No markdown, no explanation.\n"
            "2. Strictly follow the KPI definitions and table/column names in the Retrieved Knowledge Context.\n"
            "3. Round monetary/percentage outputs to 2 decimal places.\n\n"
            f"{context}\n\n"
            f"User Question: {question}\n"
        )
        if prev_error:
            prompt += f"\nPrevious SQL failed with error: {prev_error}\nFix the SQL query and return ONLY the corrected SQL."

        response = self.client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return clean_sql(response.text or "")

    def _generate_sql_offline(self, question: str) -> str:
        if self.custom_table:
            return self._generate_sql_custom_offline(question, self.custom_table)
        q = question.lower()
        best_sql = OFFLINE_TEMPLATES[0][1]
        best_hits = 0
        for keywords, sql in OFFLINE_TEMPLATES:
            # Multi-word phrases ("outside uk", "total net revenue") are more specific than
            # single words, so they count once per word.
            hits = sum(len(kw.split()) for kw in keywords if kw in q)
            if hits > best_hits:
                best_hits = hits
                best_sql = sql

        # Respect a year in the question (e.g. "across 2011") for date-based templates.
        year = re.search(r"\b(20\d{2})\b", q)
        if year and "o.invoice_date" in best_sql and "WHERE o.is_cancelled = FALSE" in best_sql:
            best_sql = best_sql.replace(
                "WHERE o.is_cancelled = FALSE",
                f"WHERE o.is_cancelled = FALSE AND EXTRACT(YEAR FROM o.invoice_date) = {year.group(1)}",
                1,
            )
        return best_sql

    def _generate_sql_custom_offline(self, question: str, table: str) -> str:
        """Smart offline SQL builder for user-uploaded tables using schema introspection."""
        q = question.lower()
        con = connect_read_only(self.db_path)
        desc = con.execute(f"DESCRIBE {table}").fetchall()
        con.close()

        num_cols = [
            c for c, t, *_ in desc
            if any(k in str(t).upper() for k in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "BIGINT"))
        ]
        cat_cols = [c for c, t, *_ in desc if c not in num_cols]

        if "preview" in q or "sample" in q or "first" in q:
            return f"SELECT * FROM {table} LIMIT 20;"
        if ("how many" in q or "row count" in q or "total rows" in q) and not cat_cols:
            return f"SELECT COUNT(*) AS total_rows FROM {table};"

        # Match mentioned categorical or numeric columns from the user's question
        chosen_cat = next((c for c in cat_cols if c.replace("_", " ") in q or c in q), cat_cols[0] if cat_cols else None)
        chosen_num = next((c for c in num_cols if c.replace("_", " ") in q or c in q), num_cols[0] if num_cols else None)

        if chosen_cat and chosen_num:
            return (
                f"SELECT {chosen_cat}, COUNT(*) AS record_count, "
                f"ROUND(SUM({chosen_num}), 2) AS total_{chosen_num}, "
                f"ROUND(AVG({chosen_num}), 2) AS avg_{chosen_num} "
                f"FROM {table} GROUP BY 1 ORDER BY total_{chosen_num} DESC LIMIT 15;"
            )
        if chosen_cat:
            return f"SELECT {chosen_cat}, COUNT(*) AS record_count FROM {table} GROUP BY 1 ORDER BY record_count DESC LIMIT 15;"
        if chosen_num:
            return (
                f"SELECT COUNT(*) AS record_count, ROUND(SUM({chosen_num}), 2) AS total_{chosen_num}, "
                f"ROUND(AVG({chosen_num}), 2) AS avg_{chosen_num}, "
                f"ROUND(MIN({chosen_num}), 2) AS min_{chosen_num}, ROUND(MAX({chosen_num}), 2) AS max_{chosen_num} "
                f"FROM {table};"
            )
        return f"SELECT * FROM {table} LIMIT 20;"

    def _summarize(self, question: str, df: pd.DataFrame, use_gemini: bool) -> str:
        if df.empty:
            return "The query executed successfully but returned 0 rows."
        if use_gemini and self.client is not None:
            preview = df.head(15).to_string(index=False)
            prompt = (
                f"User Question: {question}\n\n"
                f"Query Result (top rows):\n{preview}\n\n"
                "Write a concise 2-3 sentence executive summary highlighting the key numbers and actionable insight."
            )
            try:
                resp = self.client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                )
                if resp.text:
                    return resp.text.strip()
            except Exception:
                pass

        cols = list(df.columns)
        first_row = df.iloc[0].to_dict()
        formatted = ", ".join(f"{k}: {v}" for k, v in first_row.items())
        return (
            f"Returned {len(df)} row(s) across columns [{', '.join(cols)}]. "
            f"Top result — {formatted}."
        )

    def ask(self, question: str, top_k: int = 6) -> CopilotResult:
        start = time.perf_counter()
        context, retrieved_meta = self.retriever.format_context(question, top_k=top_k)

        if self.client is not None:
            mode = "gemini"
            sql = self._generate_sql_gemini(question, context)
            ok, df, msg = execute_safe_sql(sql, self.db_path)
            if not ok and msg.startswith("DuckDB execution error"):
                sql = self._generate_sql_gemini(question, context, prev_error=msg)
                ok, df, msg = execute_safe_sql(sql, self.db_path)
        else:
            mode = "offline_fallback"
            sql = self._generate_sql_offline(question)
            ok, df, msg = execute_safe_sql(sql, self.db_path)

        latency = round(time.perf_counter() - start, 3)
        if not ok or df is None:
            return CopilotResult(
                question=question,
                sql=sql,
                success=False,
                df=None,
                summary="Query failed validation or execution.",
                retrieved_docs=retrieved_meta,
                latency_sec=latency,
                mode=mode,
                error=msg,
            )

        summary = self._summarize(question, df, use_gemini=(mode == "gemini"))
        return CopilotResult(
            question=question,
            sql=sql,
            success=True,
            df=df,
            summary=summary,
            retrieved_docs=retrieved_meta,
            latency_sec=latency,
            mode=mode,
        )
