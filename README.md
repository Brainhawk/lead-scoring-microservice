# Lead Scoring Microservice (RandomForest + Flask + Docker)

A production-style demo microservice that trains a baseline **RandomForest** on **synthetic data** and serves real-time lead scoring via a simple **REST API**.

This repository uses **synthetic/anonymized inputs** (no proprietary datasets, no secrets).

## What it does
- Trains a baseline RandomForest model with a reproducible script
- Serializes the model to `models/model.joblib`
- Serves:
  - `GET /health`
  - `POST /score` (returns `lead_score`, `risk_band`, and simple `top_drivers`)

## Tech stack
- Python
- Flask
- scikit-learn
- pandas / numpy
- Docker

## Project structure
```
lead-scoring-microservice/
├── README.md
├── requirements.txt
├── Dockerfile
├── .env.example
├── data/sample_input.json
├── models/model.joblib
└── src/
    ├── app.py
    ├── scoring.py
    └── train.py
```

## Quickstart (local)

1) Create env + install deps
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2) Train a demo model
```bash
python src/train.py
```

3) Run the API
```bash
python src/app.py
```

Test:
```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/score -H "Content-Type: application/json" -d @data/sample_input.json
```

## Run with Docker
```bash
docker build -t lead-scoring .
docker run --rm -p 8000:8000 --env-file .env lead-scoring
```

## Notes on confidentiality
- All data is synthetic.
- No client code, credentials, or proprietary feature logic is included.
- This repo demonstrates structure and deployment patterns.
