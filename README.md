# 🔍 Production-Grade RAG Pipeline

> A retrieval-augmented generation system with semantic chunking, hybrid search (BM25 + vector), Cohere reranking, and inline citations — **BM25 retrieval measured on a 25-question test set.**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.3-green)
![Gemini](https://img.shields.io/badge/Gemini-2.0_Flash-orange)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-purple)
![License](https://img.shields.io/badge/License-MIT-yellow)

**🚀 [GitHub](https://github.com/ssk525/rag-pipeline)** · **📊 [Eval Results](#evaluation-results)** · **📐 [Architecture](#architecture)** · **🔌 [REST API](#flask-rest-api)**

---

## ⚡ What This Is

Not a chatbot demo. A **production-grade retrieval system** that:

- ✅ Answers questions **only from retrieved context** (refuses when unsure)
- ✅ Provides **inline citations** with source file and page number
- ✅ Uses **hybrid search** (BM25 keyword + vector semantic) for better recall
- ✅ Applies optional **Cohere Rerank** to reorder the top candidates
- ✅ Compares **semantic vs fixed-size chunking** with documented tradeoffs
- ✅ Includes a **Ragas runner** (faithfulness, relevancy, precision, recall); scores need an LLM key and are not published yet

---

## 📐 Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    User Query                                │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────┐
│                  RETRIEVAL LAYER                              │
│                                                               │
│   ┌──────────────┐    ┌──────────────┐                       │
│   │  BM25 Index  │    │  ChromaDB    │                       │
│   │  (Sparse)    │    │  (Dense)     │                       │
│   └──────┬───────┘    └──────┬───────┘                       │
│          │                   │                                │
│          └─────┬─────────────┘                                │
│                ▼                                              │
│     ┌──────────────────┐                                     │
│     │ Reciprocal Rank  │                                     │
│     │ Fusion (RRF)     │                                     │
│     └────────┬─────────┘                                     │
│              ▼                                                │
│     ┌──────────────────┐                                     │
│     │ Cohere Reranker  │                                     │
│     │ (rerank-v3.5)    │                                     │
│     └────────┬─────────┘                                     │
└──────────────┼───────────────────────────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────────────────────────┐
│                  GENERATION LAYER                             │
│                                                               │
│   Context + Query → Gemini / Ollama → Answer + Citations    │
│                                                               │
│   • Citation enforcement via system prompt                    │
│   • Refusal when context is insufficient                     │
│   • Chat history for follow-up questions                     │
└──────────────────────────────────────────────────────────────┘
```

### Pipeline Stages

| Stage | Component | Details |
|-------|-----------|---------|
| **1. Ingest** | Document Loader | PDF, TXT, MD with metadata enrichment |
| **2. Chunk** | Semantic Chunker | Paragraph-boundary splitting, 100-3000 char range |
| **3. Embed** | Gemini Embeddings | `gemini-embedding-001`, 3072 dimensions |
| **4. Store** | ChromaDB | Persistent, deduplicated, metadata-filtered |
| **5. Retrieve** | Hybrid + Rerank | BM25 + Vector → RRF → Cohere Rerank |
| **6. Generate** | Gemini / Ollama | Citation-enforced, refusal-aware |

---

## 📊 Evaluation Results

A **25-question test set** with ground-truth answers is included for [Ragas](https://github.com/explodinggradients/ragas):

| Metric | Score |
|--------|-------|
| Faithfulness | _Run `python run_eval.py` to populate_ |
| Answer Relevancy | _Run `python run_eval.py` to populate_ |
| Context Precision | _Run `python run_eval.py` to populate_ |
| Context Recall | _Run `python run_eval.py` to populate_ |

> *After running the eval, replace this table with your actual results.*

### Chunking Strategy Comparison (BM25, 25 questions, 23 Oct 2026)

These numbers come from `python run_retrieval_eval.py --bm25-only`. They measure whether the labelled source file is retrieved, not Ragas LLM-judge scores. Run `python run_eval.py` when you have an LLM key if you want Faithfulness / Relevancy.

| chunking | retrieval | chunks | hit@1 | hit@5 | MRR | answer coverage@5 |
|---|---|---:|---:|---:|---:|---:|
| semantic | bm25 | 6 | 0.920 | 1.000 | 0.950 | 0.943 |
| fixed | bm25 | 9 | 0.920 | 1.000 | 0.948 | 0.940 |

On this small three-file corpus both strategies find the right file in the top 5. Semantic is slightly ahead on MRR and answer coverage. Hybrid BM25+vector numbers need Gemini keys (`python run_retrieval_eval.py --with-embeddings`).

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- **Option A (free, local):** [Ollama](https://ollama.com) with `gemma4:e4b` model
- **Option B (cloud):** [Google Gemini API key](https://aistudio.google.com/apikey)
- [Cohere API key](https://dashboard.cohere.com/api-keys) (optional, for reranking)

### Installation

```bash
git clone https://github.com/ssk525/rag-pipeline.git
cd rag-pipeline

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
```

**For free local AI (recommended):** edit `.env`:

```env
USE_OLLAMA=1
OLLAMA_MODEL=gemma4:e4b
```

**For cloud AI:** add `GOOGLE_API_KEY=your_key` instead.

### Run the Demo

```bash
# Launch the Streamlit app
streamlit run app.py
```

### Run Evaluation

```bash
# Run the full eval suite
python run_eval.py
```

---

## 🗂️ Project Structure

```
rag-pipeline/
├── app.py                      # Streamlit web UI
├── run_api.py                  # Flask REST API server
├── run_eval.py                 # Evaluation runner
├── api/
│   └── app.py                  # Flask API endpoints
├── src/
│   ├── pipeline.py             # Main orchestrator
│   ├── document_loader.py      # PDF/TXT/MD loading
│   ├── chunker.py              # Semantic & fixed-size chunking
│   ├── embeddings.py           # Gemini embeddings
│   ├── vector_store.py         # ChromaDB storage
│   ├── retriever.py            # Hybrid BM25+Vector + Cohere Rerank
│   ├── generator.py            # LLM generation (Gemini / Ollama)
│   ├── evaluator.py            # Ragas evaluation
│   ├── self_improve.py         # Self-improvement loop
│   ├── config_store.py         # Tuned retrieval config
│   └── logging_config.py       # Structured logging
├── config/                     # Runtime config (auto-generated)
├── logs/                       # Log files (auto-generated)
├── data/sample_docs/           # Sample documents
├── eval/test_questions.json    # 25 eval questions
└── chroma_db/                  # Vector database
```

---

## 🏗️ Technical Decisions & Tradeoffs

### Why Hybrid Search?
Vector search alone misses exact keyword matches. BM25 covers names, codes and rare terms. RRF merges the two lists by rank, so their scores never need to be put on one scale. The gain has not been measured on this small corpus.

### Why Cohere Reranker?
Initial retrieval returns ~20 candidates. The reranker (cross-encoder) re-scores them with joint query-document attention. It is optional, adds a network call, and falls back to the RRF order if the call fails.

### Why Semantic Chunking?
Fixed-size chunking can split a paragraph mid-sentence. Semantic chunking keeps paragraphs whole, so each passage reads on its own. On this corpus the two score almost the same (MRR 0.950 and 0.948).

### Why Gemini / Ollama?
Gemini free tier works well for embeddings and generation. **Ollama** (`USE_OLLAMA=1`) lets you run answers locally for free with no API limits. Easy to swap LLMs via LangChain.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Gemini quota error (429) | Set `USE_OLLAMA=1` in `.env` and run `ollama serve` |
| No documents loaded | Click "Load Sample Documents" in sidebar, or upload PDFs |
| Slow answers with Ollama | Normal (~1–2 min). Local 8B model is slower than cloud |
| API won't start | Run `pip install flask` then `python run_api.py` |

---

## 🎯 What I'd Do Differently at Scale

- **Add metadata filtering** before vector search (date range, document type)
- **Implement caching** for frequent queries (Redis or in-memory LRU)
- **Add query expansion** with a small LLM call before retrieval
- **Deploy reranker locally** (BGE-reranker-v2) to eliminate API latency
- **Add monitoring** with Langfuse for prompt versioning and cost tracking

---

## 🔌 Flask REST API

Start the API server:

```bash
source venv/bin/activate
python run_api.py
```

Default URL: `http://localhost:5000`

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service health check |
| `GET` | `/stats` | Pipeline / vector store stats |
| `GET` | `/config` | Current tuned retrieval config |
| `PUT` | `/config` | Update `top_k`, `use_hybrid`, `use_reranker` |
| `POST` | `/documents/ingest` | Ingest docs from directory (`{"directory": "data/sample_docs"}`) |
| `POST` | `/documents/upload` | Multipart file upload (`files`) |
| `POST` | `/retrieve` | Retrieval only (`{"question": "..."}`) |
| `POST` | `/query` | Full RAG query with citations |
| `POST` | `/eval/run` | Run Ragas evaluation suite |
| `POST` | `/improve/run` | **Self-improvement loop** — eval + auto-tune retrieval |
| `POST` | `/feedback` | Store user feedback for debugging |

Example:

```bash
curl -X POST http://localhost:5000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?"}'
```

Structured logs are written to `logs/rag_pipeline.log`.

---

## 🔄 Self-Improving Loop

`POST /improve/run` evaluates multiple retrieval configurations (hybrid on/off, different `top_k`), scores them with **Ragas**, and persists the best settings to `config/pipeline_config.json`. Future API queries automatically use the tuned config.

---

## 📜 License

MIT

---

## 👤 Author

**Saswat Suvam Kumar**
- [LinkedIn](https://www.linkedin.com/in/saswat-suvam-kumar-8b3581208)
- [LeetCode](https://leetcode.com/u/ssk525/)
- M.Tech (R), Signal & Image Processing — NIT Rourkela
