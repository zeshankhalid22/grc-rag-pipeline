# GRC RAG System

## Introduction
Governance, Risk, and Compliance (GRC) teams work with large, dense standards where manual lookup is slow and error-prone. This project uses Retrieval-Augmented Generation (RAG) to make that process faster. It indexes compliance content (ISO 27002, CIS, GDPR), retrieves the most relevant passages for a question, and generates a concise answer grounded in cited source chunks. The goal is practical compliance support for faster policy drafting, control mapping, and audit readiness. Currently the project support JSON based ingestion only, It may support more ingestion methods in future.

## Key Features
- JSON ingestion pipeline for ISO 27002, CIS Controls v8.1, and GDPR datasets.
- Standard-aware chunking with metadata attached to every chunk.
- Shared FAISS vector index for semantic retrieval across all ingested standards.
- Lightweight local answer generation with `google/flan-t5-small`.
- Compact API response format with concise answer + summarized sources.

## Dataset Introduction
The repository includes:
- `data/parsed/iso_27002_parsed.json`
- `data/parsed/cis_8.1_parsed.json`
- `data/parsed/gdpr_parsed.json`

Each dataset is chunked and embedded into one shared vector store (`data/index/`). Standards remain distinguishable through metadata (`standard`, `control`, `article`, `section`, etc.).

## Setup Guide
```bash
git clone <your-repo-url>
cd grc-rag
python3 -m venv .venv
source .venv/bin/activate
cp .env.example .env
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run API:
```bash
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Ingest datasets (only needed once — the index persists on disk across server restarts):
```bash
curl -X POST http://localhost:8000/ingest/json -F "file=@data/parsed/iso_27002_parsed.json"
curl -X POST http://localhost:8000/ingest/json -F "file=@data/parsed/cis_8.1_parsed.json"
curl -X POST http://localhost:8000/ingest/json -F "file=@data/parsed/gdpr_parsed.json"
```

> `data/index/` is excluded from version control (see `.gitignore`). Do not commit index files.

Sample queries:
```bash
# ISO 27002 — access control mechanisms
curl -X POST http://localhost:8000/query/ \
  -H "Content-Type: application/json" \
  -d '{"query":"What access control mechanisms does ISO 27002 recommend?"}'

# GDPR — breach notification obligations
curl -X POST http://localhost:8000/query/ \
  -H "Content-Type: application/json" \
  -d '{"query":"What are the GDPR requirements for personal data breach notification?"}'

# CIS Controls — software asset management
curl -X POST http://localhost:8000/query/ \
  -H "Content-Type: application/json" \
  -d '{"query":"Which CIS safeguards apply to inventory and control of software assets?"}'
```

## Conclusion
The project now has a clean baseline for ingestion, retrieval, and concise grounded answering across multiple compliance standards. It is structured for iterative improvements in ranking quality, prompt tuning, and production hardening.
