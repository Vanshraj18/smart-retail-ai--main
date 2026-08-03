"""
Module C1 - Unified Pipeline.
Loads (or lazily prepares to load) all three model services once, so the API
doesn't pay a cold-start model-loading cost on every request. Call `warm_up()`
from the FastAPI startup event.
"""
import logging

from app.config import (
    CHATBOT_MODEL_PATH,
    FACE_RECOGNIZER_PATH,
    PRODUCT_CLASSIFIER_PATH,
    SENTIMENT_MODEL_PATH,
)
from app.services.chatbot_service import chatbot_service
from app.services.cv_service import face_recognition_service, product_classifier_service
from app.services.nlp_service import sentiment_service

logger = logging.getLogger("smart_retail_ai.pipeline")


def warm_up():
    """Eagerly load every model that is already trained, and warn about any that aren't."""
    checks = [
        ("product classifier", PRODUCT_CLASSIFIER_PATH, product_classifier_service),
        ("face recognizer", FACE_RECOGNIZER_PATH, face_recognition_service),
        ("sentiment model", SENTIMENT_MODEL_PATH, sentiment_service),
        ("chatbot model", CHATBOT_MODEL_PATH, chatbot_service),
    ]
    for name, path, service in checks:
        if path.exists():
            try:
                service._load()
                logger.info("Loaded %s successfully.", name)
            except Exception as exc:  # pragma: no cover
                logger.warning("Found %s file but failed to load: %s", name, exc)
        else:
            logger.warning(
                "%s not found at %s. Run `python scripts/train_all_models.py` to generate it.",
                name,
                path,
            )
