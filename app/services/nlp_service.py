"""
Module B1 + B2 - Text preprocessing and sentiment analysis.

Baseline model: TF-IDF + Logistic Regression / SVM (as specified in the brief).
To upgrade to DistilBERT, see notebooks/03_sentiment_model_training.py for a
documented path using HuggingFace `transformers` — kept optional since it adds
a heavy dependency not needed for the baseline deliverable.
"""
from typing import Dict

import joblib

from app.config import SENTIMENT_LOG_PATH, SENTIMENT_MODEL_PATH, SENTIMENT_VECTORIZER_PATH
from app.utils.storage import append_row, now_iso
from app.utils.text_utils import clean_text


class SentimentService:
    def __init__(self):
        self._model = None
        self._vectorizer = None

    def _load(self):
        if self._model is None:
            if not SENTIMENT_MODEL_PATH.exists():
                raise RuntimeError(
                    "Sentiment model not found. Run `python scripts/train_all_models.py` first."
                )
            self._model = joblib.load(SENTIMENT_MODEL_PATH)
            self._vectorizer = joblib.load(SENTIMENT_VECTORIZER_PATH)

    def predict(self, text: str) -> Dict:
        self._load()
        cleaned = clean_text(text)
        vec = self._vectorizer.transform([cleaned])
        pred = self._model.predict(vec)[0]
        proba = self._model.predict_proba(vec)[0]
        classes = self._model.classes_
        confidence = float(max(proba))

        append_row(
            SENTIMENT_LOG_PATH,
            {
                "timestamp": now_iso(),
                "text": text,
                "sentiment": pred,
                "confidence": round(confidence, 4),
            },
        )

        return {
            "sentiment": pred,
            "confidence": round(confidence, 4),
            "class_probabilities": {c: round(float(p), 4) for c, p in zip(classes, proba)},
        }


sentiment_service = SentimentService()
