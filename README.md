# Talk to Your Data: Plain-English Questions to SQL Answers

[![tests](https://github.com/Subham-Kumar08/sql-rag-analytics-copilot/actions/workflows/tests.yml/badge.svg)](https://github.com/Subham-Kumar08/sql-rag-analytics-copilot/actions/workflows/tests.yml)

**[Open the live app](https://sql-rag-analytics-copilot-9qhuxgljjoijwudrkxeesk.streamlit.app/)** · Data: UCI Online Retail, 541,909 real transactions

## The business problem

Managers wait hours or days for an analyst to write a SQL query for a simple question like "Which countries bring the most revenue?". Asking a chatbot to write the SQL is faster, but it often gets the business rules wrong, for example by counting cancelled orders as sales.

This app lets anyone type a question in plain English and get back a correct, safe SQL query, a chart, a table and a short summary.

## Results

| What | Result |
| :--- | :--- |
| Data cleaned | 541,909 raw rows → 534,129 clean line items (5,268 duplicates and 2,512 bad prices removed) |
| Warehouse | 4-table star schema in DuckDB: customers, products, orders, order_items |
| Answer accuracy | **20 of 20** benchmark questions return exactly the same answer as hand-written "gold" SQL |
| Safety | Blocks every write command, multi-statement injection, and attempts to read files or URLs (14 automated tests) |
| Speed | About 0.02 seconds per answer in built-in mode |

Business findings from the data:

- **£10.64M** net revenue from **19,960** completed orders (average order value **£533**).
- **65.6%** of identified customers bought more than once, with an average lifetime value of **£2,049**.
- Guest checkouts are only 7% of orders but average **£1,229** per order, more than double registered customers (£480). They look like wholesale buyers worth converting into accounts.
- The Netherlands is the biggest market outside the UK (**£285K**).

## How it works

```text
Question in plain English
   │
   ▼
Find the relevant table descriptions, KPI definitions and example queries
(TF-IDF search over a small knowledge base)
   │
   ▼
Write the SQL (Google Gemini 2.5 Flash, or built-in templates when there is no API key)
   │
   ▼
Safety check: one read-only SELECT only, no file or URL access
   │
   ▼
Run on DuckDB in read-only mode → chart, table, summary
```

The KPI definitions are written once (for example, "net revenue excludes cancelled invoices"), so every generated query follows the same business rules.

You can also upload your own CSV or Excel file. Column names are cleaned automatically and the app learns the new table's columns. Uploads stay private to your own browser session.

## Run it locally

```bash
git clone https://github.com/Subham-Kumar08/sql-rag-analytics-copilot.git
cd sql-rag-analytics-copilot
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py          # open the app
pytest -v                     # run the 14 tests
python tests/benchmark.py     # check the 20-question accuracy benchmark
```

The cleaned database (`data/retail.duckdb`) is included. To rebuild it from the raw UCI file, run `python src/data_pipeline.py`.

To use live Gemini instead of the built-in templates, copy `.env.example` to `.env` and add a free `GEMINI_API_KEY` from Google AI Studio, or paste the key in the app sidebar.

## Project structure

```text
app.py                  Streamlit app
src/data_pipeline.py    Cleans the raw data and builds the DuckDB warehouse
src/rag_retriever.py    Knowledge base search (tables, KPIs, example SQL)
src/copilot.py          Turns a question into SQL, runs it, writes the summary
src/sql_validator.py    Read-only safety checks
tests/                  Safety tests and the accuracy benchmark
```

## Limitations and next steps

- The 20/20 benchmark runs in built-in template mode. Gemini mode handles new kinds of questions, but its accuracy depends on the model and is not part of the benchmark yet.
- The benchmark questions are close to the template topics. A harder test set with new question types is the next step.

## Tech stack

Python, Pandas, DuckDB, SQL (CTEs, window functions), scikit-learn (TF-IDF), Google Gemini API, Streamlit, Plotly, Pytest
