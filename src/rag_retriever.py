"""RAG Knowledge Base & Retriever for Real UCI Online Retail Schemas, KPIs, and SQL Examples."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.sql_validator import connect_read_only


@dataclass
class KnowledgeDoc:
    doc_id: str
    doc_type: str  # "schema" | "kpi" | "sql_example"
    title: str
    content: str


KNOWLEDGE_BASE: List[KnowledgeDoc] = [
    # --- Table Schemas ---
    KnowledgeDoc(
        doc_id="schema_customers",
        doc_type="schema",
        title="Table: customers (identified customers)",
        content=(
            "Table `customers` columns: "
            "customer_id (BIGINT, PK), country (VARCHAR, e.g. 'United Kingdom', 'Germany', 'France'), "
            "first_order_date (TIMESTAMP)."
        ),
    ),
    KnowledgeDoc(
        doc_id="schema_products",
        doc_type="schema",
        title="Table: products (distinct SKUs)",
        content=(
            "Table `products` columns: "
            "stock_code (VARCHAR, PK), description (VARCHAR, product name), "
            "avg_unit_price (DOUBLE, GBP)."
        ),
    ),
    KnowledgeDoc(
        doc_id="schema_orders",
        doc_type="schema",
        title="Table: orders (invoices from Dec 2010 to Dec 2011)",
        content=(
            "Table `orders` columns: "
            "invoice_no (VARCHAR, PK), customer_id (BIGINT, nullable for guest checkouts, FK -> customers.customer_id), "
            "country (VARCHAR), invoice_date (TIMESTAMP), "
            "is_cancelled (BOOLEAN: TRUE for cancelled/returned invoices), "
            "is_guest (BOOLEAN: TRUE when customer_id is NULL)."
        ),
    ),
    KnowledgeDoc(
        doc_id="schema_order_items",
        doc_type="schema",
        title="Table: order_items (534K+ line items)",
        content=(
            "Table `order_items` columns: "
            "order_item_id (BIGINT, PK), invoice_no (VARCHAR, FK -> orders.invoice_no), "
            "stock_code (VARCHAR, FK -> products.stock_code), "
            "quantity (BIGINT, negative for cancelled items), "
            "unit_price (DOUBLE, GBP), line_revenue (DOUBLE = quantity * unit_price)."
        ),
    ),
    # --- Business KPI Glossary ---
    KnowledgeDoc(
        doc_id="kpi_net_revenue",
        doc_type="kpi",
        title="KPI: Net Revenue & Completed Order Volume",
        content=(
            "Net Revenue (completed sales in GBP) is SUM(oi.line_revenue) WHERE o.is_cancelled = FALSE. "
            "Cancelled Value is ABS(SUM(oi.line_revenue)) WHERE o.is_cancelled = TRUE. "
            "Always join `orders o ON oi.invoice_no = o.invoice_no` to filter cancellations accurately."
        ),
    ),
    KnowledgeDoc(
        doc_id="kpi_aov",
        doc_type="kpi",
        title="KPI: Average Order Value (AOV)",
        content=(
            "Average Order Value (AOV) is Net Revenue divided by distinct completed invoices: "
            "ROUND(SUM(oi.line_revenue) / NULLIF(COUNT(DISTINCT o.invoice_no), 0), 2) "
            "WHERE o.is_cancelled = FALSE."
        ),
    ),
    KnowledgeDoc(
        doc_id="kpi_cancellation_rate",
        doc_type="kpi",
        title="KPI: Cancellation Rate (%)",
        content=(
            "Cancellation Rate (%) = ROUND(100.0 * COUNT(DISTINCT CASE WHEN o.is_cancelled THEN o.invoice_no END) "
            "/ NULLIF(COUNT(DISTINCT o.invoice_no), 0), 2)."
        ),
    ),
    KnowledgeDoc(
        doc_id="kpi_repeat_ltv",
        doc_type="kpi",
        title="KPI: Repeat Customer Rate & Customer LTV",
        content=(
            "Repeat Customer Rate (%) is the share of identified customers (o.customer_id IS NOT NULL AND o.is_cancelled = FALSE) "
            "who placed 2 or more distinct completed invoices. "
            "Customer Lifetime Value (LTV) is total Net Revenue per customer_id."
        ),
    ),
    # --- Few-Shot Verified SQL Examples ---
    KnowledgeDoc(
        doc_id="sql_monthly_revenue",
        doc_type="sql_example",
        title="Example: Monthly Net Revenue Trend",
        content=(
            "Question: What is the monthly net revenue trend? "
            "SQL: SELECT DATE_TRUNC('month', o.invoice_date) AS month, "
            "ROUND(SUM(oi.line_revenue), 2) AS net_revenue, COUNT(DISTINCT o.invoice_no) AS total_orders "
            "FROM orders o JOIN order_items oi ON o.invoice_no = oi.invoice_no "
            "WHERE o.is_cancelled = FALSE GROUP BY 1 ORDER BY 1;"
        ),
    ),
    KnowledgeDoc(
        doc_id="sql_top_countries",
        doc_type="sql_example",
        title="Example: Top Countries by Revenue and AOV",
        content=(
            "Question: Which countries generate the most net revenue and highest AOV? "
            "SQL: SELECT o.country, ROUND(SUM(oi.line_revenue), 2) AS net_revenue, "
            "COUNT(DISTINCT o.invoice_no) AS total_orders, "
            "ROUND(SUM(oi.line_revenue) / NULLIF(COUNT(DISTINCT o.invoice_no), 0), 2) AS aov "
            "FROM orders o JOIN order_items oi ON o.invoice_no = oi.invoice_no "
            "WHERE o.is_cancelled = FALSE GROUP BY 1 ORDER BY net_revenue DESC LIMIT 10;"
        ),
    ),
    KnowledgeDoc(
        doc_id="sql_top_products",
        doc_type="sql_example",
        title="Example: Top Products by Net Revenue",
        content=(
            "Question: What are the top 10 best selling products by net revenue? "
            "SQL: SELECT p.stock_code, p.description, SUM(oi.quantity) AS units_sold, "
            "ROUND(SUM(oi.line_revenue), 2) AS net_revenue "
            "FROM order_items oi JOIN orders o ON oi.invoice_no = o.invoice_no "
            "JOIN products p ON oi.stock_code = p.stock_code "
            "WHERE o.is_cancelled = FALSE GROUP BY 1, 2 ORDER BY net_revenue DESC LIMIT 10;"
        ),
    ),
]


class RAGRetriever:
    """Retrieves top-k relevant schemas, KPI rules, and SQL examples using TF-IDF + Cosine Similarity."""

    def __init__(self, docs: List[KnowledgeDoc] | None = None) -> None:
        self.docs = docs or KNOWLEDGE_BASE
        self.corpus = [f"{d.doc_type} {d.title} {d.content}" for d in self.docs]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform(self.corpus)

    def retrieve(self, query: str, top_k: int = 6) -> List[tuple[KnowledgeDoc, float]]:
        """Return top-k documents ranked by cosine similarity."""
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_matrix).flatten()
        ranked_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.docs[i], float(round(scores[i], 4))) for i in ranked_indices]

    def format_context(self, query: str, top_k: int = 6) -> tuple[str, List[dict]]:
        """Format retrieved documents into a prompt-ready context block and structured metadata."""
        hits = self.retrieve(query, top_k=top_k)
        hit_ids = {doc.doc_id for doc, _ in hits}
        schema_docs = [d for d in self.docs if d.doc_type == "schema" and d.doc_id not in hit_ids]

        lines = ["### Retrieved Knowledge Context (RAG):"]
        retrieved_meta = []
        for doc, score in hits:
            lines.append(f"- [{doc.doc_type.upper()}] {doc.title} (sim={score:.3f}): {doc.content}")
            retrieved_meta.append(
                {"id": doc.doc_id, "type": doc.doc_type, "title": doc.title, "score": score}
            )
        if schema_docs:
            lines.append("\n### Additional Database Schema Reference:")
            for doc in schema_docs:
                lines.append(f"- {doc.title}: {doc.content}")
        return "\n".join(lines), retrieved_meta


def build_docs_from_duckdb(db_path: Path) -> List[KnowledgeDoc]:
    """Dynamically inspect any DuckDB database to build RAG schema, sample-value, and SQL docs."""
    con = connect_read_only(db_path)
    tables = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
    docs: List[KnowledgeDoc] = []

    for tbl in tables:
        row_count = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        desc_rows = con.execute(f"DESCRIBE {tbl}").fetchall()

        col_descriptions = []
        cat_cols = []
        num_cols = []
        for col_name, col_type, *_ in desc_rows:
            type_upper = str(col_type).upper()
            if any(t in type_upper for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "BIGINT")):
                num_cols.append(col_name)
                col_descriptions.append(f"{col_name} ({col_type})")
            else:
                cat_cols.append(col_name)
                samples = con.execute(
                    f"SELECT DISTINCT {col_name} FROM {tbl} WHERE {col_name} IS NOT NULL LIMIT 3"
                ).fetchall()
                sample_vals = ", ".join(repr(str(s[0])[:30]) for s in samples)
                hint = f", e.g. {sample_vals}" if sample_vals else ""
                col_descriptions.append(f"{col_name} ({col_type}{hint})")

        docs.append(
            KnowledgeDoc(
                doc_id=f"schema_{tbl}",
                doc_type="schema",
                title=f"Table: {tbl} ({row_count:,} rows)",
                content=f"Table `{tbl}` columns: " + ", ".join(col_descriptions) + ".",
            )
        )

        # Add a dynamic few-shot SQL example so even custom tables get grounded syntax
        if cat_cols and num_cols:
            docs.append(
                KnowledgeDoc(
                    doc_id=f"sql_agg_{tbl}",
                    doc_type="sql_example",
                    title=f"Example: Breakdown of {num_cols[0]} by {cat_cols[0]}",
                    content=(
                        f"Question: Summarize {num_cols[0]} by {cat_cols[0]} in {tbl}. "
                        f"SQL: SELECT {cat_cols[0]}, COUNT(*) AS row_count, "
                        f"ROUND(SUM({num_cols[0]}), 2) AS total_{num_cols[0]}, "
                        f"ROUND(AVG({num_cols[0]}), 2) AS avg_{num_cols[0]} "
                        f"FROM {tbl} GROUP BY 1 ORDER BY total_{num_cols[0]} DESC LIMIT 15;"
                    ),
                )
            )

    con.close()
    return docs

