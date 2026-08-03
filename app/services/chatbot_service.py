"""
Module B3 - Hybrid FAQ/support chatbot.

Strategy:
1. Rule-based exact/substring matching against known patterns first (fast, precise,
   great for FAQs like "store hours" / "return policy").
2. ML fallback: TF-IDF + classifier predicts the closest intent when no rule
   matches, then a random response is chosen from that intent's response pool.
3. If the ML model's confidence is below a threshold, respond with a graceful
   "I don't understand" fallback and log it for future intents.json curation.
"""
import json
import random
from typing import Dict

import joblib

from app.config import CHAT_LOG_PATH, CHATBOT_MODEL_PATH, CHATBOT_VECTORIZER_PATH, INTENTS_PATH
from app.utils.storage import append_row, now_iso
from app.utils.text_utils import basic_normalize

CONFIDENCE_THRESHOLD = 0.35


class ChatbotService:
    def __init__(self):
        self._model = None
        self._vectorizer = None
        self._intents = None
        self._responses_by_tag = {}
        self._patterns_by_tag = {}

    def _load(self):
        if self._model is None:
            if not CHATBOT_MODEL_PATH.exists():
                raise RuntimeError(
                    "Chatbot model not found. Run `python scripts/train_all_models.py` first."
                )
            self._model = joblib.load(CHATBOT_MODEL_PATH)
            self._vectorizer = joblib.load(CHATBOT_VECTORIZER_PATH)
            with open(INTENTS_PATH, "r", encoding="utf-8") as f:
                self._intents = json.load(f)["intents"]
            for intent in self._intents:
                self._responses_by_tag[intent["tag"]] = intent["responses"]
                self._patterns_by_tag[intent["tag"]] = [p.lower() for p in intent["patterns"]]

    def _rule_based_match(self, message: str) -> str:
        """Simple substring rule matching. Returns tag or None."""
        norm = basic_normalize(message)
        for tag, patterns in self._patterns_by_tag.items():
            for pattern in patterns:
                pattern_norm = basic_normalize(pattern)
                if pattern_norm and pattern_norm in norm:
                    return tag
        return None

    def reply(self, message: str) -> Dict:
        self._load()

        tag = self._rule_based_match(message)
        method = "rule_based"
        confidence = 1.0

        if tag is None:
            norm = basic_normalize(message)
            vec = self._vectorizer.transform([norm])
            proba = self._model.predict_proba(vec)[0]
            classes = self._model.classes_
            best_idx = proba.argmax()
            confidence = float(proba[best_idx])
            method = "ml_fallback"
            if confidence >= CONFIDENCE_THRESHOLD:
                tag = classes[best_idx]
            else:
                tag = "fallback"

        if tag == "fallback" or tag not in self._responses_by_tag:
            response = (
                "I'm not sure I understood that. Could you rephrase, or ask about "
                "order status, returns, store hours, shipping, or payments?"
            )
            tag = "fallback"
        else:
            response = random.choice(self._responses_by_tag[tag])

        append_row(
            CHAT_LOG_PATH,
            {
                "timestamp": now_iso(),
                "message": message,
                "matched_intent": tag,
                "method": method,
                "confidence": round(confidence, 4),
                "response": response,
            },
        )

        return {
            "reply": response,
            "matched_intent": tag,
            "method": method,
            "confidence": round(confidence, 4),
        }


chatbot_service = ChatbotService()
