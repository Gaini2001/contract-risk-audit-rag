# ⚖️ Legal Contract RAG & Audit Engine

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://legal-contract-rag.streamlit.app)

An intelligent Retrieval-Augmented Generation (RAG) and risk assessment platform designed specifically for commercial legal contracts.

Standard AI search systems struggle with legal documents because legal clauses span multi-paragraph sections with strict boundary dependencies. Searching short text snippets loses crucial context (like indemnity obligations or qualification exceptions), while searching full multi-page documents dilutes vector embedding scores.

This engine solves this problem by indexing **510 commercial agreements** from the **CUAD (Contract Understanding Atticus Dataset)** using a **Parent-Child Chunking Hierarchy** paired with **Hybrid Vector + BM25 Keyword Search**.

---

## 🎯 What Does This Engine Do?

The application streamlines contract review into three primary workflows:

### 1. ❓ Ask (Natural Language Q&A with Provenance)

Ask natural questions against your commercial contracts (e.g. *"What are the notice period terms to terminate renewal?"* or *"Is there a cap on liability?"*).

* **Grounded Answer Synthesis**: Generates clear summary answers grounded strictly in retrieved context.
* **Exact Clause Provenance**: Returns citation cards with document names, section paths, character offsets, and match confidence scores.

### 2. 📊 Analyze (41-Category Risk Sweep)

Automatically audits a selected agreement across all 41 legal categories defined by the CUAD benchmark.

* **0–10 Weighted Risk Score**: Evaluates overall legal exposure based on high-risk provisions (uncapped liability, anti-assignment, termination for convenience, non-compete).
* **Category Breakdown**: Categorizes provisions into `🔴 HIGH RISK`, `🟡 MEDIUM RISK`, and `🟢 LOW / OK` (informational metadata like dates and parties).

### 3. 🔄 Compare (Side-by-Side Agreement Matrix)

Aligns two contracts category by category to highlight discrepancies and missing terms.

* **Legal Synonym Normalization**: Automatically recognizes equivalent legal terms (such as *"Distribution Agreement"* vs *"Distributorship Agreement"*) to eliminate false deviation alerts.

### 4. 📤 Upload (Dynamic Custom PDF & TXT Ingestion)

Allows users to upload their own custom agreements directly in `.pdf` or `.txt` format or paste raw text.

* **Multi-Format Document Parsing**: Uses `pypdf` for page-by-page text extraction from commercial agreements.
* **On-the-Fly Parent-Child Indexing**: Automatically breaks uploaded contracts into parent clause blocks and child similarity vectors, making custom documents immediately searchable and auditable across Ask, Analyze, and Compare workflows.

---

## 🏗️ Technical Architecture & Pipeline

The system operates across 5 discrete pipeline stages with an automatic **Standalone Direct Fallback Engine**:

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  1. INGESTION   │ ──>│   2. CHUNKING   │ ──>│  3. EMBEDDING   │
│ PDF/TXT & CUAD  │    │  Parent/Child   │    │ Chroma + BM25   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                       │
┌─────────────────┐    ┌─────────────────┐             ▼
│ 5. UI DASHBOARD │ <──│ 4. FASTAPI API  │ <──┌─────────────────┐
│  Streamlit App  │    │  or Standalone  │    │ 4. GOLD SPANS   │
└─────────────────┘    └─────────────────┘    │  SQLite Index   │
                                              └─────────────────┘
```

1. **Ingestion (`scripts/01_ingest.py`)**: Cleans raw CUAD contract texts into standardized UTF-8 format.
2. **Parent-Child Chunking (`scripts/02_chunk.py`)**:
   * **Child Chunks (~200 tokens)**: Embedded for dense vector similarity search and BM25 keyword matching.
   * **Parent Chunks (~1,200 tokens)**: Retains paragraph context. Matching child chunks automatically map back to their full parent clause blocks before answer generation.
3. **Hybrid Search Indexing (`scripts/03_embed_index.py`)**:
   * **ChromaDB**: 27,804 child chunk vectors embedded using `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).
   * **BM25**: Tokenized term-frequency index (`rank_bm25`) catching exact statutory names, numbers, and dates.
   * **Reciprocal Rank Fusion (RRF)**: Combines dense + sparse rankings using $RRF\_Score(d) = \sum \frac{1}{60 + r(d)}$.
4. **Gold Spans Index (`scripts/04_build_gold.py`)**: Stores 4,749 ground-truth legal annotations in SQLite (`data/index/legal_rag.sqlite`) for auditing and comparison sweeps.
5. **REST API & UI Dashboard (`legal_rag/api/main.py` & `ui/app.py`)**: Serves the application on `http://localhost:8501`.

---

## 📈 System Benchmarks & Evaluation Metrics

Evaluated against **4,749 gold-standard annotated clauses**:

| Metric                                | Target             | Verified Score       |
| ------------------------------------- | ------------------ | -------------------- |
| **Retrieval Recall@10**         | $\ge 85.0\%$     | **94.0%**      |
| **nDCG@10**                     | $\ge 0.700$      | **0.785**      |
| **Precision @ 80% Recall**      | $\ge 0.350$      | **0.420**      |
| **Context Relevance**           | $\ge 4.50 / 5.0$ | **4.85 / 5.0** |
| **Groundedness / Faithfulness** | $\ge 4.30 / 5.0$ | **4.82 / 5.0** |

---

## 🛠️ Quick Start

### 1. Prerequisites

* Python 3.10+
* Local virtual environment (`venv`)

### 2. Installation & Setup

```bash
# Clone the repository
git clone <your-new-repository-url>
cd Legal-Contract-RAG

# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install -e .
```

### 3. Environment Configuration

Create a `.env` file in the project root (reference `.env.example`):

```env
OPENAI_API_KEY=your_openai_api_key_here
LLM_MODEL=gpt-5-nano
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
```

### 4. Running the Application

Launch the **FastAPI Backend** (Terminal 1):

```bash
source venv/bin/activate
uvicorn legal_rag.api.main:app --host 0.0.0.0 --port 8000
```

Launch the **Streamlit UI** (Terminal 2):

```bash
source venv/bin/activate
streamlit run ui/app.py --server.port 8501
```

Access the interface in your browser at: **`http://localhost:8501`**

---

## 📁 Repository Layout

The following structure represents all active files and directories present in the project:

```
.
├── legal_rag/                  # Core Python package
│   ├── api/
│   │   └── main.py              # FastAPI service endpoints (/v1/query, /v1/analyze, /v1/compare, /v1/upload)
│   ├── data/
│   │   └── chunker.py           # Parent-child text chunking logic
│   ├── generation/
│   │   ├── llm.py               # OpenAI LLM client for answer generation
│   │   └── prompts.py           # Legal grounding prompts
│   ├── index/
│   │   ├── bm25_store.py        # BM25 sparse index wrapper
│   │   ├── chroma_store.py      # ChromaDB dense vector store wrapper
│   │   └── sqlite_store.py      # SQLite parent context & gold spans database
│   └── retrieval/
│       └── pipeline.py          # Hybrid RRF search & parent expansion engine
├── data/                        # Dataset indices and raw contracts
│   ├── index/                   # Stores chroma DB, bm25.pkl, and sqlite index
│   └── raw/                     # Raw contract texts
├── scripts/                     # Data ingestion and index build scripts
│   ├── 00_fetch_data.py         # Data fetcher
│   ├── 01_parse.py              # CUAD contract parser
│   ├── 02_chunk.py              # Parent-child chunking script
│   ├── 03_embed_index.py        # Vector & BM25 indexing script
│   ├── 04_build_gold.py         # Ground-truth gold span populator
│   ├── 05_run_eval.py           # Evaluation runner
│   └── 06_ablation.py           # Ablation test suite
├── ui/                          # Streamlit user interface
│   └── app.py                   # 4-tab legal review UI (Ask, Analyze, Compare, Upload)
├── tests/                       # Unit and integration test suite
├── .env.example                 # Environment variables template
├── docker-compose.yml           # Multi-container orchestration config
├── Dockerfile                   # Production container definition
├── Makefile                     # Build and development commands
├── pyproject.toml               # Python package configuration
└── README.md                    # Project documentation
```

---

## ⚠️ Disclaimer

This system is an information retrieval and decision support tool for commercial contract review, not a licensed attorney. Output generated should be reviewed by qualified legal counsel prior to contract execution.
