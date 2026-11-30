# Natural Language-to-SQL & RAG Analytics Copilot (UCI Online Retail)

An AI-powered Business Intelligence copilot built on the **real-world UCI Online Retail dataset (541,909 raw transactions)** that translates plain-English business questions into **validated, read-only DuckDB SQL** using **Retrieval-Augmented Generation (RAG)** over database schemas, business KPI rules, and verified SQL examples.

## Problem It Solves
Non-technical stakeholders wait hours or days for ad-hoc SQL reports, while naive Text-to-SQL prompts hallucinate column names or miscalculate KPIs (e.g., forgetting to exclude cancelled `'C'`-prefixed invoices or negative quantities). This copilot grounds SQL generation with a RAG knowledge base and enforces strict read-only SQL guardrails.

## Features
- **Pre-Loaded Real Warehouse:** 541,909 raw UCI Online Retail transactions cleaned into a 4-table DuckDB star schema (`534K+` line items).
- **Bring Your Own Data (CSV / Excel):** Upload any `.csv` or `.xlsx` file in the sidebar—columns are auto-sanitized into an isolated DuckDB database, and the RAG retriever dynamically indexes the new table schema and sample values.
- **SQL Safety Guardrails:** Blocks DDL/DML and multi-statement SQL injection before read-only DuckDB execution.

## Architecture
```text
User Question
   │
   ▼
[RAG Retriever (TF-IDF + Cosine Similarity)]
   ├─► Normalized DuckDB Schemas (4 tables, 566K+ total rows)
   ├─► Business KPI Glossary (Net Revenue, AOV, Cancellation Rate, Repeat Rate, LTV)
   └─► Verified Few-Shot SQL Examples
   │
   ▼
[SQL Generator (Gemini 2.5 Flash + 1-Step Self-Correction / Offline Fallback)]
   │
   ▼
[SQL Safety Validator (Read-only SELECT/WITH, blocks DDL/DML & multi-statements)]
   │
   ▼
[DuckDB Read-Only Execution] ──► [Plotly Auto-Chart + Executive Summary in Streamlit]
```

## Real-World Dataset & ETL Pipeline (`src/data_pipeline.py`)
Source: **UCI Machine Learning Repository — Online Retail Dataset** (`541,909` raw UK e-commerce transactions, Dec 2010 – Dec 2011).
- **ETL Cleaning Audit:** Removed **5,268** exact duplicate rows and **2,512** invalid (`UnitPrice <= 0`) rows; flagged `'C'`-prefixed/negative-quantity cancellations and guest checkouts (`CustomerID IS NULL`).
- **Normalized DuckDB Warehouse (`data/retail.duckdb`):**
  - `customers`: **4,371** rows
  - `products`: **3,828** rows
  - `orders`: **23,796** rows
  - `order_items`: **534,129** rows

## Tech Stack
- **Database & ETL:** Python, Pandas, DuckDB, OpenPyXL
- **RAG & AI:** Scikit-learn (TF-IDF + Cosine Similarity), Google Gemini 2.5 Flash (`google-genai`)
- **Frontend & Visualization:** Streamlit, Plotly
- **Testing & Benchmarking:** Pytest (9/9 SQL safety tests passing), 20-question KPI benchmark

## Quick Start
```powershell
cd sql-rag-copilot
.\.venv\Scripts\python.exe src\data_pipeline.py
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe tests\benchmark.py
.\.venv\Scripts\streamlit.exe run app.py
```
To enable live Gemini 2.5 Flash SQL generation, copy `.env.example` to `.env` and add your free `GEMINI_API_KEY` from Google AI Studio (or enter it in the Streamlit sidebar).
