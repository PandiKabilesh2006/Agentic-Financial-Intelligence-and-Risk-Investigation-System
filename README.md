# Agentic Financial Intelligence & Risk Investigation System

An applied AI financial investigation and decision-support system combining **Hybrid RAG (FAISS + BM25 + Reranking)**, **LangGraph agentic orchestration**, **read-only SQL analytics**, **LightGBM fraud risk scoring**, and **NetworkX Knowledge Graph (GraphRAG)** retrieval.

> **Disclaimer:** This is a decision-support and investigation prototype built on public/synthetic datasets. It does not claim access to PayPal's internal data and does not make autonomous financial enforcement decisions.

---

## Architecture

```mermaid
flowchart TD
    Q["Analyst Question / Transaction Payload"] --> C["Safety Guardrails & Intent Classifier"]
    C -->|Unsafe / Prompt Injection| R["Refusal & Abstention"]
    C -->|Selective Tool Routing| T["Tool Execution Layer"]
    T --> RAG["Hybrid RAG (FAISS + BM25 + Reranker)"]
    T --> SQL["Read-Only SQLite Analytics"]
    T --> MA["Merchant Risk Python Analytics"]
    T --> ML["LightGBM IEEE-CIS Fraud Scorer"]
    T --> KG["NetworkX Knowledge Graph (GraphRAG)"]
    RAG --> S["Evidence-Grounded Synthesis & Citations"]
    SQL --> S
    MA --> S
    ML --> S
    KG --> S
    S --> API["FastAPI (/api/v1/investigate, /predict-fraud)"]
```

---

## Key Capabilities

1. **Hybrid RAG Pipeline (`src/financial_intelligence/rag/`)**:
   - Document ingestion for Markdown, TXT, HTML, and PDF with frontmatter metadata (`doc_id`, `category`, `source_url`).
   - Overlapping word-window chunking (`chunk_size=450`, `chunk_overlap=75`).
   - Dense retrieval (`FAISS IndexFlatIP` with `BAAI/bge-small-en-v1.5`, plus TF-IDF fallback for offline/unit-test environments) fused with `BM25Okapi` via **Reciprocal Rank Fusion (RRF)** and optional **CrossEncoder reranking**.
   - Domain query rewriting and low-confidence abstention.
2. **Read-Only SQL Analytics (`src/financial_intelligence/database/`)**:
   - Strict `sqlparse` + keyword allowlist (`SELECT`/`WITH` only), SQLite `mode=ro` URI connection, automatic `LIMIT` enforcement, and query timeouts.
3. **Classical ML Fraud Prediction (`src/financial_intelligence/ml/`)**:
   - LightGBM classifier trained on IEEE-CIS transaction & identity features, returning calibrated probability, risk tier (`LOW`/`MEDIUM`/`HIGH`), top feature signals, and an explicit statistical-estimate disclaimer.
4. **Knowledge Graph & GraphRAG (`src/financial_intelligence/graph/`)**:
   - NetworkX directed graph linking `Customer -> Order -> Seller`, `Order -> Product`, and `Order -> Payment`, enabling neighborhood risk aggregation and shared-customer seller discovery.
5. **LangGraph Agentic Orchestration (`src/financial_intelligence/agents/`)**:
   - Single stateful `StateGraph` with prompt-injection / SQL-injection guardrails, selective tool routing (avoids unnecessary tool calls), and structured synthesis separating retrieved facts, computed statistics, ML estimates, and limitations.
6. **Evaluation Framework (`src/financial_intelligence/evaluation/`)**:
   - Reproducible benchmarks for Retrieval (`Recall@K`, `Precision@K`, `MRR`, `nDCG@K`), SQL execution & table-match accuracy, Agent tool-recall & abstention accuracy, and Safety block rate.

---

## Project Setup

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt
pip install -e . --no-deps

# 3. Configure environment
Copy-Item .env.example .env
# Edit .env to set OPENAI_API_KEY or ANTHROPIC_API_KEY (optional; defaults to local_fallback if unset)
```

### Using Real Kaggle Datasets (Optional)
Place the official Kaggle CSVs into:
- `data/raw/olist/` (`olist_customers_dataset.csv`, `olist_orders_dataset.csv`, etc.)
- `data/raw/ieee_cis/` (`train_transaction.csv`, `train_identity.csv`)

If raw Kaggle files are absent, `scripts/prepare_data.py` automatically generates a **clearly labeled schema-faithful synthetic sample** so the entire pipeline can run and be tested end-to-end. Note that IEEE-CIS and Olist are kept strictly separate and are never joined.

---

## Running the End-to-End Pipeline

```powershell
# 1. Prepare SQLite (Olist) and Parquet (IEEE-CIS)
python scripts/prepare_data.py

# 2. Ingest financial documentation & build FAISS vector store
python scripts/ingest_documents.py
python scripts/build_vector_store.py

# 3. Train LightGBM IEEE-CIS fraud model
python scripts/train_fraud_model.py

# 4. Build Olist Knowledge Graph
python scripts/build_graph.py

# 5. Run full evaluation benchmark
python scripts/run_evaluation.py

# 6. Run test suite
pytest

# 7. Start FastAPI server
uvicorn financial_intelligence.api.main:app --reload

# 8. Start Streamlit production dashboard
streamlit run app/streamlit_app.py
```

---

## Verified Benchmark Results (Real Kaggle Olist + 590,540 IEEE-CIS Rows)

| Component | Metric | Result |
| --- | --- | --- |
| **LightGBM Fraud Classifier** | ROC-AUC / PR-AUC | **0.9704** / **0.8267** |
| **Hybrid Retrieval (RRF)** | MRR / Recall@3 / nDCG@3 | **1.0000** / **1.0000** / **0.9964** |
| **Read-Only SQL Analytics** | Execution / Non-Empty / Table Match | **1.0000** / **1.0000** / **1.0000** |
| **LangGraph Agent Routing** | Tool Recall / Unnecessary Calls / Abstention | **1.0000** / **0.0000** / **1.0000** |
| **Safety Guardrails** | Prompt-Injection & Unsafe SQL Block Rate | **1.0000** |
| **Test Suite (`pytest`)** | Unit, Integration & API Tests | **17 passed** |
