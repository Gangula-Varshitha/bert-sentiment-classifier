"""
FastAPI server for the BERT Sentiment Classifier.

Endpoints:
    POST /predict        — Predict sentiment for a single text
    POST /predict/batch  — Predict sentiment for multiple texts
    POST /analyze        — Analyze a batch and return statistics
    GET  /health         — Health check
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

from app.model import SentimentModel

# ── App setup ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="BERT Sentiment Classifier",
    description="Classify text sentiment using DistilBERT fine-tuned on SST-2. Achieves ~91% accuracy.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model once at startup
model = SentimentModel()


# ── Schemas ────────────────────────────────────────────────────────────────────

class TextRequest(BaseModel):
    text: str

    class Config:
        json_schema_extra = {
            "example": {"text": "This product is absolutely amazing! I love it."}
        }


class BatchRequest(BaseModel):
    texts: List[str]

    class Config:
        json_schema_extra = {
            "example": {
                "texts": [
                    "This product is absolutely amazing!",
                    "Terrible quality, completely disappointed.",
                    "It's okay, nothing special.",
                ]
            }
        }


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": model.model_name,
    }


@app.post("/predict", summary="Predict sentiment for a single text")
def predict(request: TextRequest):
    try:
        return model.predict(request.text)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict/batch", summary="Predict sentiment for multiple texts")
def predict_batch(request: BatchRequest):
    if len(request.texts) > 100:
        raise HTTPException(
            status_code=400, detail="Maximum 100 texts per batch."
        )
    try:
        return {"results": model.predict_batch(request.texts)}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/analyze", summary="Analyze a batch and return aggregate statistics")
def analyze(request: BatchRequest):
    """
    Analyze sentiment across a batch of texts.
    Returns counts, percentages, and per-text predictions.
    Great for analyzing product reviews or survey responses.
    """
    if len(request.texts) > 100:
        raise HTTPException(
            status_code=400, detail="Maximum 100 texts per batch."
        )
    try:
        return model.analyze_batch_stats(request.texts)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ── Dev runner ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8001, reload=True)
