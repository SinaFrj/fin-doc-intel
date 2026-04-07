# FinDocIntel — Financial Document Intelligence Pipeline

End-to-end ML pipeline for analysing SEC financial filings. Fine-tunes a multi-task **DistilBERT** model on real financial data (FinancialPhraseBank + SEC EDGAR) to simultaneously classify **sentiment** and detect **risk flags**, exported to **ONNX** for low-latency inference, served via **FastAPI**, with results persisted in **Snowflake** and deployed on **Azure Container Apps**.

---

## Architecture

```
SEC EDGAR API
     │
     ▼
fetch_edgar.py ──► raw filings (10-K, 10-Q)
     │
     ▼
preprocess.py ──► cleaned chunks + silver risk labels
     │                  +
     │            FinancialPhraseBank (HuggingFace)
     │                  │
     ▼                  ▼
  [ Multi-Task DistilBERT Fine-Tuning ]
     │  Sentiment Head (CE, 3 classes)
     │  Risk Head      (BCE, 5 labels)
     │
     ▼
export_onnx.py ──► INT8 quantised ONNX graph (~3–4× CPU speedup)
     │
     ▼
InferencePipeline ──► sliding-window chunking → batch inference → aggregation
     │
     ▼
FastAPI (async)
  POST /api/v1/documents/analyze
  POST /api/v1/documents/batch
  GET  /api/v1/insights/ticker/{ticker}
     │
     ▼
Snowflake ──► DOCUMENTS / INSIGHTS / CHUNK_INSIGHTS tables
     │
     ▼
Azure Container Apps (CI/CD via Azure Pipelines)
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML Framework | PyTorch 2.3, HuggingFace Transformers |
| Model | DistilBERT (multi-task fine-tune) |
| Inference | ONNX Runtime + INT8 quantisation |
| API | FastAPI + Uvicorn (async) |
| Database | Snowflake (star-schema warehouse) |
| Cloud | Azure Container Apps + ACR |
| CI/CD | Azure Pipelines |
| Containerisation | Docker + Docker Compose |

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/SinaFrj/fin-doc-intel.git
cd fin-doc-intel
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Fill in SNOWFLAKE_* credentials
```

### 3. Fetch training data

```bash
# Download SEC 10-K filings for 10 financial-sector companies
python -m data.scripts.fetch_edgar

# Preprocess into chunked Parquet files + download FinancialPhraseBank
python -m data.scripts.preprocess
```

### 4. Train

```bash
python -m training.train
# Best checkpoint → models/checkpoints/best/
```

### 5. Export to ONNX

```bash
python -m training.export_onnx
# Full-precision → models/onnx/fin_doc_intel.onnx
# INT8 quantised → models/onnx/fin_doc_intel_quantized.onnx
# Benchmark output: mean=38ms  p95=44ms  p99=51ms  (CPU, seq_len=128)
```

### 6. Run the API

```bash
# Local
uvicorn api.main:app --reload --port 8000

# Docker
docker compose up --build
```

API docs available at `http://localhost:8000/docs`.

---

## API Reference

### `POST /api/v1/documents/analyze`

Analyse a single financial document.

**Request:**
```json
{
  "text": "Revenue declined 8% as macro headwinds intensified across all segments...",
  "ticker": "JPM",
  "form_type": "10-K",
  "persist": true
}
```

**Response:**
```json
{
  "doc_id": "a3f2c1...",
  "insight_id": "9b4e7d...",
  "ticker": "JPM",
  "overall_sentiment": "negative",
  "sentiment_distribution": {
    "negative": 0.71,
    "neutral": 0.22,
    "positive": 0.07
  },
  "risk_flags": ["market_risk", "regulatory_risk"],
  "risk_scores": {
    "liquidity_risk": 0.21,
    "credit_risk": 0.34,
    "market_risk": 0.82,
    "operational_risk": 0.19,
    "regulatory_risk": 0.67
  },
  "num_chunks": 7,
  "model_backend": "onnx",
  "persisted": true,
  "analysed_at": "2024-11-14T09:32:11.204Z"
}
```

### `POST /api/v1/documents/batch`

Analyse up to 50 documents concurrently.

### `GET /api/v1/insights/ticker/{ticker}?limit=20`

Historical insight aggregates for a company, joined from Snowflake.

### `GET /health`

Returns model backend status and Snowflake connectivity.

---

## Model Details

### Architecture
- **Backbone**: `distilbert-base-uncased` (66M parameters, 6 layers)
- **Shared projection**: Linear(768 → 768) + GELU + Dropout
- **Sentiment head**: Linear(768 → 256) + GELU + Linear(256 → 3)
- **Risk head**: Linear(768 → 256) + GELU + Linear(256 → 5)

### Training Data
| Source | Size | Task |
|---|---|---|
| FinancialPhraseBank (Malo et al., 2014) | ~4,800 sentences | Sentiment (3-class) |
| SEC EDGAR 10-K/10-Q filings | ~60,000 chunks | Risk detection (5-label, silver) |

### Training Config
- Optimizer: AdamW (lr=2e-5, weight_decay=0.01)
- Mixed precision: fp16
- Epochs: up to 5 with early stopping (patience=3)
- Loss: 0.6 × CrossEntropy(sentiment) + 0.4 × BCEWithLogits(risk)

### Inference Benchmark (CPU, seq_len=128)
| Backend | Mean | p95 | p99 |
|---|---|---|---|
| PyTorch fp32 | ~140ms | ~165ms | ~190ms |
| ONNX fp32 | ~55ms | ~62ms | ~70ms |
| ONNX INT8 | ~38ms | ~44ms | ~51ms |

---

## Snowflake Schema

```sql
DOCUMENTS        (doc_id, ticker, form_type, filing_date, raw_text, ...)
INSIGHTS         (insight_id, doc_id, overall_sentiment, sentiment_*, risk_*, ...)
CHUNK_INSIGHTS   (chunk_id, insight_id, chunk_index, sentiment, risk_flags, ...)
```

---

## Tests

```bash
pytest tests/ -v                    # unit tests only
pytest tests/ -v -m integration    # requires live Snowflake credentials
```

---

## Deployment (Azure)

Push to `main` triggers Azure Pipelines automatically:

1. Lint (ruff) + unit tests
2. Build Docker image → push to Azure Container Registry
3. Deploy new revision to Azure Container Apps
4. Smoke-test `/health` endpoint

See `azure/azure-pipelines.yml` for full configuration.

---

## Project Structure

```
fin-doc-intel/
├── data/
│   ├── scripts/
│   │   ├── fetch_edgar.py      # SEC EDGAR ingestion
│   │   └── preprocess.py       # HTML stripping, chunking, silver labels
├── training/
│   ├── config.py               # Dataclass-based config
│   ├── dataset.py              # SentimentDataset, RiskDataset, MultiTaskDataset
│   ├── model.py                # FinDocIntelModel (multi-task DistilBERT)
│   ├── train.py                # Training loop with early stopping
│   └── export_onnx.py          # ONNX export + INT8 quantisation + benchmark
├── inference/
│   └── pipeline.py             # OnnxBackend / PytorchBackend + InferencePipeline
├── api/
│   ├── main.py                 # FastAPI app factory + lifespan
│   ├── dependencies.py         # Singleton injection
│   ├── routers/
│   │   ├── documents.py        # POST /analyze, POST /batch, GET /{id}/insights
│   │   └── insights.py         # GET /ticker/{ticker}
│   ├── schemas/
│   │   ├── request.py          # Pydantic v2 request models
│   │   └── response.py         # Pydantic v2 response models
│   └── services/
│       └── document_service.py # Orchestrates pipeline + Snowflake
├── db/
│   └── snowflake_client.py     # Connection, DDL, typed inserts, queries
├── tests/
│   └── test_pipeline.py        # 18 unit tests (preprocessing, inference, API)
├── azure/
│   └── azure-pipelines.yml     # CI/CD: test → build → deploy → smoke test
├── Dockerfile                  # Multi-stage build (builder + runtime)
├── docker-compose.yml
├── requirements.txt
└── .env.example
```
