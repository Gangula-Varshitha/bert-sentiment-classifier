# 🧠 BERT Sentiment Classifier

A production-ready sentiment analysis API using **DistilBERT** fine-tuned on SST-2. Classifies text as positive or negative with ~91% accuracy, supporting single predictions, batch processing, and aggregate analytics.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![FastAPI](https://img.shields.io/badge/FastAPI-0.112-teal?logo=fastapi)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📐 Architecture

```
Input Text
    │
    ▼
Tokenizer  (WordPiece, max 512 tokens)
    │
    ▼
DistilBERT Encoder  (6 layers, 66M parameters)
    │
    ▼
[CLS] Token Representation
    │
    ▼
Classification Head  (Linear → Softmax)
    │
    ▼
POSITIVE / NEGATIVE + Confidence Score
```

---

## ✨ Features

- 🎯 **~91% accuracy** on SST-2 benchmark
- ⚡ **Fast inference** — DistilBERT is 40% smaller and 60% faster than BERT-base
- 📦 **Batch processing** — analyze up to 100 texts in one API call
- 📊 **Aggregate analytics** — get positive/negative counts and percentages across a dataset
- 🔌 **REST API** — FastAPI with auto-generated Swagger docs
- 💻 **Runs locally** — no API keys needed

---

## 🚀 Quick Start

### 1. Clone & install
```bash
git clone https://github.com/Gangula-Varshitha/bert-sentiment-classifier.git
cd bert-sentiment-classifier
pip install -r requirements.txt
```

### 2. Start the server
```bash
uvicorn app.main:app --reload --port 8001
```

Visit `http://localhost:8001/docs` for the interactive API explorer.

### 3. Predict sentiment
```bash
curl -X POST "http://localhost:8001/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is absolutely amazing!"}'
```

**Response:**
```json
{
  "text": "This product is absolutely amazing!",
  "sentiment": "POSITIVE",
  "confidence": 0.9998,
  "emoji": "😊"
}
```

---

## 📡 API Endpoints

| Method | Endpoint          | Description                            |
|--------|-------------------|----------------------------------------|
| GET    | `/health`         | Health check + model info              |
| POST   | `/predict`        | Single text sentiment prediction       |
| POST   | `/predict/batch`  | Batch prediction (up to 100 texts)     |
| POST   | `/analyze`        | Batch analysis with aggregate stats    |

---

## 📊 Example: Batch Analysis

```bash
curl -X POST "http://localhost:8001/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "Absolutely love this product!",
      "Terrible quality, very disappointed.",
      "Best purchase I have made this year.",
      "Broke after two days, waste of money."
    ]
  }'
```

**Response:**
```json
{
  "total": 4,
  "positive": 2,
  "negative": 2,
  "positive_pct": 50.0,
  "negative_pct": 50.0,
  "avg_confidence": 0.9987,
  "predictions": [...]
}
```

---

## 🗂️ Project Structure

```
bert-sentiment-classifier/
├── app/
│   ├── main.py       # FastAPI server & endpoints
│   └── model.py      # DistilBERT model wrapper & inference
├── notebooks/
│   └── demo.ipynb    # Interactive demo & evaluation
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📊 Model Performance

| Metric     | Value                                    |
|------------|------------------------------------------|
| Model      | distilbert-base-uncased-finetuned-sst-2  |
| Accuracy   | ~91.3% on SST-2 benchmark               |
| Parameters | 66M (vs 110M for BERT-base)             |
| Inference  | ~50ms per text (CPU)                    |

---

## 🛠️ Tech Stack

| Component  | Technology                    |
|------------|-------------------------------|
| Model      | DistilBERT (HuggingFace)      |
| Framework  | PyTorch + Transformers        |
| API        | FastAPI + Uvicorn             |
| Tokenizer  | WordPiece (max 512 tokens)    |

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built by [Varshitha Reddy Gangula](https://www.linkedin.com/in/varshithagangula080602/)*
