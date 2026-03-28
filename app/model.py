"""
BERT Sentiment Model - Loading and inference logic.
Uses a pre-trained DistilBERT model fine-tuned on SST-2 (positive/negative sentiment).
"""

from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch
from typing import List, Dict, Any


# ── Model config ───────────────────────────────────────────────────────────────
# Using distilbert-base-uncased-finetuned-sst-2-english:
# - Fine-tuned on Stanford Sentiment Treebank (SST-2)
# - 91.3% accuracy on SST-2 benchmark
# - Lightweight (66M params vs BERT-base 110M) — faster inference
MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"


class SentimentModel:
    """
    Wrapper around a HuggingFace sentiment classification pipeline.

    Supports:
        - Single text inference
        - Batch inference (much faster for multiple texts)
        - Confidence scores
    """

    def __init__(self, model_name: str = MODEL_NAME):
        print(f"[Model] Loading '{model_name}'...")
        device = 0 if torch.cuda.is_available() else -1
        self.classifier = pipeline(
            "sentiment-analysis",
            model=model_name,
            device=device,
            truncation=True,
            max_length=512,
        )
        self.model_name = model_name
        print(f"[Model] Ready on {'GPU' if device == 0 else 'CPU'}.")

    def predict(self, text: str) -> Dict[str, Any]:
        """
        Predict sentiment for a single text.

        Returns:
            {
                "text": str,
                "sentiment": "POSITIVE" | "NEGATIVE",
                "confidence": float (0-1),
                "emoji": "😊" | "😞"
            }
        """
        text = text.strip()
        if not text:
            raise ValueError("Input text cannot be empty.")

        result = self.classifier(text)[0]
        sentiment = result["label"]
        confidence = round(result["score"], 4)

        return {
            "text": text,
            "sentiment": sentiment,
            "confidence": confidence,
            "emoji": "😊" if sentiment == "POSITIVE" else "😞",
        }

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Predict sentiment for a list of texts (batch processing).
        Much faster than calling predict() in a loop.

        Returns:
            List of prediction dicts, same format as predict().
        """
        texts = [t.strip() for t in texts if t.strip()]
        if not texts:
            raise ValueError("No valid texts provided.")

        results = self.classifier(texts)
        return [
            {
                "text": text,
                "sentiment": r["label"],
                "confidence": round(r["score"], 4),
                "emoji": "😊" if r["label"] == "POSITIVE" else "😞",
            }
            for text, r in zip(texts, results)
        ]

    def analyze_batch_stats(self, texts: List[str]) -> Dict[str, Any]:
        """
        Analyze a batch of texts and return aggregate statistics.
        Useful for analyzing product reviews, survey responses, etc.

        Returns:
            {
                "total": int,
                "positive": int,
                "negative": int,
                "positive_pct": float,
                "negative_pct": float,
                "avg_confidence": float,
                "predictions": List[dict]
            }
        """
        predictions = self.predict_batch(texts)
        total = len(predictions)
        positive = sum(1 for p in predictions if p["sentiment"] == "POSITIVE")
        negative = total - positive
        avg_confidence = round(
            sum(p["confidence"] for p in predictions) / total, 4
        )

        return {
            "total": total,
            "positive": positive,
            "negative": negative,
            "positive_pct": round(positive / total * 100, 1),
            "negative_pct": round(negative / total * 100, 1),
            "avg_confidence": avg_confidence,
            "predictions": predictions,
        }
