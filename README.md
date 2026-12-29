# Retail AI Assistant

Sales analytics, review classification, ChromaDB policy RAG, and a five-agent system for a Pakistan retail dataset (5 cities, PKR, 6 months).

**Live demo:** <!-- TODO: paste Vercel URL --> _coming soon_
**Repository:** <!-- TODO: paste GitHub repo URL --> _coming soon_


## Dataset & Assignment

Built for the **AI Hackathon: Retail Business Intelligence System** (6 hours, team of 3-4, 100 marks). Full brief: [docs/assignment-brief.txt](docs/assignment-brief.txt). All data is synthetic and for educational purposes.

| File | Contents |
|---|---|
| `data/orders.csv` | 5,015 sales records including duplicates (order, date, city, product, units, discount, channel, status) |
| `data/products.csv` | 12 products with category and price in PKR |
| `data/reviews.csv` | 1,200 unlabeled customer reviews |
| `data/examples.csv` | 25 labeled examples for category understanding, excluded from final evaluation |
| `data/Knowledge_Base/` | 6 company documents: Return, Warranty, Delivery, Billing, Order Fulfillment policies + Product Catalog |

Relationships: `orders.product_id = products.product_id`, `reviews.order_id = orders.order_id`. Revenue = Units x Price x (1 - Discount/100), Completed orders only.

| Task | Marks | Where it lives |
|---|---|---|
| 1. Data analysis & review classification | 40 | `run_pipeline.py`, `src/analysis.py`, `src/classifier.py`, Dashboard + Reviews tabs |
| 2. RAG & vector database | 25 | `src/rag.py` (ChromaDB locally, TF-IDF on Vercel), cited chat answers, insufficient-information refusal |
| 3. Multi-agent system | 35 | `src/agents.py` (Manager, Data Analyst, Classification, Knowledge, Recommendation), agent trace in chat |

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env          # optional: add your GROQ_API_KEY
python run_pipeline.py        # Task 1 & 2: CSVs, 6 charts, ChromaDB vector store
python app.py                 # Web UI at http://127.0.0.1:5000
python chat.py                # Terminal demo
python -m pytest -q           # Test suite (mocked Groq, 0 API quota used)
```

> **First-run ChromaDB download:** ChromaDB uses its local default embedding model (`all-MiniLM-L6-v2` via ONNX). On the first run of `run_pipeline.py`, `app.py`, or `chat.py`, it downloads once (~79 MB) and caches locally — run `python run_pipeline.py` before your demo so it is ready offline. Zero Groq tokens are used for embeddings.


## Screenshots

| Dashboard | Visualizations |
|---|---|
| ![Dashboard](images/dashboard.png) | ![Charts](images/dashboard-charts.png) |

| Reviews | Policy RAG chat |
|---|---|
| ![Reviews](images/reviews.png) | ![Chat RAG](images/chat-rag.png) |

| Refund answer + insufficient-information refusal | Multi-agent recommendation |
|---|---|
| ![Refund and refusal](images/chat-refund-no-info.png) | ![Recommendation](images/chat-recommendation.png) |

## Deployment (Vercel)

The Flask app deploys to Vercel as a serverless function (`api/index.py` imports `app.py`, `vercel.json` rewrites all routes to it).

- Install command uses `requirements-vercel.txt` (Flask, pandas, numpy, Groq, dotenv). ChromaDB, scikit-learn, and matplotlib are excluded to fit serverless limits.
- Without ChromaDB, the Knowledge Agent automatically uses the built-in TF-IDF cosine index (`src/tfidf.py`) over the same 27 policy chunks, with the same citations and refusal guard. The dashboard KPI shows which backend is active.
- Set `GROQ_API_KEY` in Vercel project environment variables. Without it, the deployed app runs in Offline Mode.
- Charts are pre-generated PNGs from `run_pipeline.py`, included via `includeFiles` in `vercel.json`.

## Groq LLM Configuration

- Copy `.env.example` to `.env` and set `GROQ_API_KEY`. Never commit `.env` or share the key.
- Default model: **`openai/gpt-oss-120b`** (override with `GROQ_MODEL`).
- Built for Groq free-plan limits (**10 RPM, 100 RPD, 8K TPM, 200K TPD**):
  - At most **2 LLM calls per question** (1 structured JSON routing call + 1 synthesis/recommendation call).
  - **0 LLM calls** for disk cache hits, price lookups, simple single-metric queries, and unsupported refusals.
  - `reasoning_effort="low"`, `include_reasoning=False`, tight `max_completion_tokens`, top 3 retrieved chunks only, static system prompt first.
  - Disk cache (`outputs/llm_cache.json`) keyed by normalized question + data version hash + model.
- Without `GROQ_API_KEY`, the app runs completely in **Offline Mode** with clear badges. Every error case (401, 429, daily limit, timeout, network, 5xx, 400, model unavailable, empty/truncated/invalid JSON, hallucinated citation) logs a redacted line to `outputs/errors.log` and falls back to the offline answer.

## Architecture

| Agent | Role | File |
|---|---|---|
| Manager | Routes via rules or strict JSON Schema Groq call; manages cache & 2-call cap | `src/agents.py` |
| Data Analyst | Computes sales KPIs, trends, and city/product/month filters | `src/agents.py` |
| Classification | Keyword rules + char-ngram TF-IDF fallback; optional single-batch hook | `src/agents.py`, `src/classifier.py` |
| Knowledge | ChromaDB persistent cosine search locally; TF-IDF cosine fallback on Vercel (`src/tfidf.py`); `[file#chunk]` citations, refusal guard | `src/rag.py` |
| Recommendation | Priority scoring + policy-backed improvement recommendations | `src/agents.py` |


## Verified Results

| Measure | Value |
|---|---|
| Orders cleaned | 5,015 → 5,000 (15 exact duplicates removed, 0 missing values) |
| Net revenue (Completed, after discount) | PKR 96,508,360 |
| Top 5 products | Cooler (24.51M), Air Fryer (16.99M), Headphones (8.95M), Fan (8.52M), Webcam (7.39M) |
| Online vs Store | Online PKR 48,322,790 vs Store PKR 48,185,570 |
| Most defect complaints | Earbuds, 37 (9.4 per 100 completed orders) |
| Positive / Delivery / Defect / Billing / Fulfillment | 639 / 190 / 184 / 102 / 85 |
| `data/examples.csv` classifier check | Baseline rules: **68.0% (17/25)**; after refining rules & TF-IDF threshold (0.3 → 0.45): **100.0% (25/25)** |

### Key Output Files (`outputs/`)
- `predictions.csv` — official submission format (`review_id,predicted_label`, 1,200 rows)
- `classified_reviews.csv` — full classified reviews with text & method
- `clean_orders.csv`, `monthly_trend.csv`, `channel_comparison.csv`, `defect_rates.csv`, `product_priorities.csv`, `feedback_by_category.csv`
- `charts/` — 6 PNG visualizations
- `chromadb/` — persistent ChromaDB cosine vector store (27 chunks)

## Web UI Features
- Responsive from **360 px** phones to desktop with zero horizontal scroll and ≥ 44 px touch targets.
- **Chat**: example chips, Enter to send, loading/typing state, agent trace, expandable citations, token count, copy, retry, clear chat, AI vs Offline/Fallback badge.
- **Dashboard**: KPI cards, review breakdown, priority table, 6 expandable charts.
- **Reviews**: filter by category, product, and search text; download filtered/full CSV.
- Light & dark mode toggle, keyboard-accessible tabs, safe DOM rendering (no raw HTML injection).

## Assumptions & Limitations
- Revenue counts Completed orders only, after discount (Returned/Cancelled excluded).
- `data/examples.csv` (25 rows) is used only as a separate check, **never** inside the 1,200-row `predictions.csv` output. Because rules were updated after inspecting the 8 baseline misses (`68.0% → 100.0%`), the updated `25/25` score is a development check, **not** blind held-out accuracy.
- Rules were written around the 25 distinct review sentences in `reviews.csv` plus general patterns from `examples.csv`; unseen wording may classify less reliably.
- Each question is standalone (no conversation history) to minimize prompt tokens.
- If `GROQ_API_KEY` is not set, the live Groq API path is untested (all error cases are verified with mocked tests).

## 1. System Architecture

```mermaid
flowchart TD
    U["User (Web UI at 127.0.0.1:5000 or chat.py)"] --> APP["Flask app.py (validates input <= 500 chars)"]
    APP --> MGR["Manager Agent (src/agents.py)"]
    MGR --> CACHE{"Disk Cache hit?\n(question + data hash + model)"}
    CACHE -- "Yes (0 tokens)" --> OUT["JSON Answer + Trace + Citations + Tokens"]
    CACHE -- "No" --> RULE{"Simple rule query?\n(price, single metric, etc.)"}
    RULE -- "Yes (0 LLM calls)" --> AGENTS
    RULE -- "No + GROQ_API_KEY set" --> LLM1["Groq Call 1: Structured JSON Route\n(agents + city/product/month)"]
    LLM1 --> VAL["Validate against allowed values\n(fallback to rule router on error)"]
    VAL --> AGENTS

    subgraph AGENTS["Specialist Agents (Python computes every number)"]
        DA["Data Analyst Agent\n(Pandas, clean_orders)"]
        CL["Classification Agent\n(Rules + TF-IDF fallback)"]
        KN["Knowledge Agent\n(ChromaDB + cosine similarity)"]
        RE["Recommendation Agent\n(Priority score + top policies)"]
    end

    KN --> CHROMA[("ChromaDB PersistentClient\n27 chunks, all-MiniLM-L6-v2")]
    AGENTS --> REFUSE{"Supported?"}
    REFUSE -- "No (refusal / empty store)" --> OUT
    REFUSE -- "Yes + AI needed + calls < 2" --> LLM2["Groq Call 2: Word Answer / Recommendations\n(top 3 chunks + compact findings)"]
    LLM2 --> CITE{"All [file#chunk] citations\nin retrieved set?"}
    CITE -- "Yes" --> SAVE["Save to llm_cache.json"] --> OUT
    CITE -- "No / any error" --> FALLBACK["Offline Python answer\n+ clear fallback notice"] --> OUT
```

### Path of One Question Through the System
Example: **"Analyze customer complaints and recommend improvements based on company policies."**

1. **Input check (`app.py` / `ManagerAgent.ask`)**: checks it is non-empty and at most 500 characters.
2. **Cache check (`AnswerCache`)**: hashes `model + data_version + normalized question`. If found, returns immediately with **0 LLM calls and 0 tokens**.
3. **Routing (`ManagerAgent`)**: recognizes a recommendation + complaint question and runs the `Recommendation Agent` (with trace showing `Manager Agent → Data Analyst Agent → Classification Agent → Knowledge Agent → Recommendation Agent`).
4. **Python computation (never the LLM)**:
   - `Data Analyst Agent` gives completed net revenue per product (Cooler PKR 24,508,150, etc.).
   - `Classification Agent` provides review counts (`Delivery 190`, `Product Defect 184`, `Billing 102`, `Order Fulfillment 85`, `Positive Feedback 639`) and defect rates (Earbuds 37, 9.4 per 100 completed orders).
   - `Recommendation Agent` calculates the priority score (equal weight on normalized revenue, defect rate, and return rate) → **1. Cooler (80.0), 2. Earbuds (64.3), 3. Air Fryer (56.9)**.
   - `Knowledge Agent` searches ChromaDB for policy chunks matching each complaint category.
5. **Grounded synthesis (only if `GROQ_API_KEY` is set)**:
   - Sends a short static system prompt, compact findings, and **only the top 3 policy chunks** to `openai/gpt-oss-120b` (`reasoning_effort="low"`, `include_reasoning=False`, `max_completion_tokens=900`).
   - Checks every `[file#chunk]` citation in the reply against the allowed retrieved chunk IDs. If any citation was invented, or if Groq fails in any way, it falls back to the offline Python answer.
6. **UI display**: shows the answer, **"AI answer"** or **"Offline answer"** badge, agent trace chips, tokens used, and expandable source citations.

---

## 2. What Each File Does

| File | Responsibility |
|---|---|
| `src/analysis.py` | Loads CSVs with column/empty/malformed checks, removes 15 duplicate rows (`5,015 → 5,000`), calculates net revenue (Completed only, after discount), monthly trends, summaries, and SHA-256 `data_version()`. |
| `src/classifier.py` | Classifies 1,200 reviews into 5 categories using transparent regex keyword rules, with char-ngram TF-IDF cosine fallback (`>= 0.3`). Includes an optional `llm_batch_fn` hook for unique unmatched texts only (unused when rules match everything). |
| `src/rag.py` | Splits `data/Knowledge_Base/*.txt` into 27 chunks, embeds locally using ChromaDB's default ONNX model (`all-MiniLM-L6-v2`), stores in `outputs/chromadb/` with cosine distance, rebuilds only when document hash changes, and enforces refusal threshold + term coverage check. |
| `src/llm.py` | Official `groq` SDK wrapper (`openai/gpt-oss-120b`). Reads `GROQ_API_KEY` from `.env`. Handles Structured Outputs routing, grounded synthesis, citation validation, disk caching, secret redaction, error logging to `outputs/errors.log`, and every error fallback. |
| `src/agents.py` | Contains all 5 agents (`Manager`, `Data Analyst`, `Classification`, `Knowledge`, `Recommendation`), enforces max 2 LLM calls per question and 0-call rules for simple lookups/refusals. |
| `run_pipeline.py` | Runs Tasks 1 & 2 end-to-end: writes `outputs/predictions.csv` (`review_id,predicted_label`), cleaned/classified CSVs, channel & category comparisons, 6 charts in `outputs/charts/`, builds ChromaDB store, and checks `data/examples.csv` separately. |
| `app.py` | Flask backend serving the responsive UI, `/ask`, `/api/dashboard`, `/api/reviews`, `/api/reviews/download`, `/api/health`, and `/charts/<name>`. |
| `templates/index.html`, `static/style.css`, `static/app.js` | Responsive 3-tab UI (Chat, Dashboard, Reviews) with light/dark mode, copy/retry buttons, expandable citations, token display, and safe DOM rendering (no raw HTML injection). |
| `chat.py` | Terminal demo interface. |
| `tests/test_system.py` | Pytest suite covering verified metrics, ChromaDB lazy rebuild & empty store, CSV errors, all mocked Groq error paths (0 API quota used), citation rejection, caching, and Flask endpoints. |
| `.env.example` / `.gitignore` | Template for `GROQ_API_KEY` and Git rules preventing `.env`, caches, and logs from being committed. |

---

## 3. Why Each Design Choice Was Made

- **ChromaDB instead of SQLite**: `chromadb.PersistentClient` stores embeddings natively with HNSW cosine distance search (`hnsw:space: cosine`) and metadata filtering (`source`, `title`, `chunk_id`). It rebuilds only when the SHA-256 hash of the KB changes.
- **Chunking**: Policy files are short, clean paragraphs separated by blank lines, so **one paragraph = one chunk**. `Product_Catalog.txt` is tabular, so **one product line = one chunk** (plus one warranty rule chunk). That gives **27 clean, self-contained chunks** with exact citations like `[Billing_Policy.txt#1]`.
- **Local default embeddings (`all-MiniLM-L6-v2` via ONNX)**: Uses **0 Groq tokens**, runs offline after a one-time download, and understands paraphrases (e.g., "ship" vs "deliver") much better than raw TF-IDF.
- **Refusal threshold (`MIN_SCORE = 0.45` + `MIN_COVERAGE = 0.75`)**: Measured empirically on this KB. All 11 tested answerable questions scored `0.506–0.856` with `1.00` term coverage. Most unanswerable questions scored `<= 0.445`. However, `"What is the shipping cost to Karachi?"` scored **`0.669`** because it shares "Karachi" and "delivery" vocabulary — the **term-coverage guard** caught the unknown word `cost` (`0.67 < 0.75`) and refused correctly.
- **Groq `openai/gpt-oss-120b`**: Fast inference with native Structured Outputs (`json_schema`, `strict: True`) and configurable `reasoning_effort`.
- **Low token use**: Free plan limits are **10 RPM, 100 RPD, 8K TPM, 200K TPD**. So we use: max 2 calls/question, 0 calls for cache/price/simple metrics/refusals, `reasoning_effort="low"`, `include_reasoning=False`, tight `max_completion_tokens` (260 routing, 900 synthesis), top 3 chunks only, compact summaries (no raw CSV rows, no chat history), and short static system prompts first.
- **Error handling**: Every failure mode (missing key, 401, 429 short vs long `retry-after`, daily limit, timeout, network, 5xx with max 2 retries, 400, 404/model unavailable, empty/truncated/invalid JSON, hallucinated citation, missing/malformed CSV, empty store, empty/overlong input) shows a clear user message and falls back gracefully with no stack traces and redacted logs.
- **No raw HTML injection**: `static/app.js` renders model text using `document.createElement` and `textContent` only (never `innerHTML`), eliminating XSS risk.

---

