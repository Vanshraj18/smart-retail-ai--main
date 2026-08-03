"""
Central configuration for the Smart Retail AI Platform.
Reads from environment variables (see .env.example) with sane defaults.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(exist_ok=True)

# --- Security ---
# Simple API key header auth to "simulate production security" (per project spec).
API_KEY = os.getenv("API_KEY", "dev-secret-key-change-me")
API_KEY_HEADER_NAME = "x-api-key"
DISABLE_AUTH = os.getenv("DISABLE_AUTH", "false").lower() == "true"

# --- Model file paths ---
PRODUCT_CLASSIFIER_PATH = MODELS_DIR / "product_classifier.pkl"
PRODUCT_LABELS_PATH = MODELS_DIR / "product_labels.pkl"

FACE_RECOGNIZER_PATH = MODELS_DIR / "face_recognizer.yml"
FACE_LABELS_PATH = MODELS_DIR / "face_labels.pkl"
HAAR_CASCADE_PATH = MODELS_DIR / "haarcascade_frontalface_default.xml"

SENTIMENT_MODEL_PATH = MODELS_DIR / "sentiment_model.pkl"
SENTIMENT_VECTORIZER_PATH = MODELS_DIR / "sentiment_vectorizer.pkl"

CHATBOT_MODEL_PATH = MODELS_DIR / "chatbot_model.pkl"
CHATBOT_VECTORIZER_PATH = MODELS_DIR / "chatbot_vectorizer.pkl"
INTENTS_PATH = DATA_DIR / "intents.json"

# --- Logs (act as a lightweight "database" for the dashboard) ---
VISITS_LOG_PATH = LOGS_DIR / "customer_visits.csv"
SENTIMENT_LOG_PATH = LOGS_DIR / "reviews_log.csv"
CHAT_LOG_PATH = LOGS_DIR / "chat_logs.csv"

# Face match confidence threshold (LBPH: LOWER distance = better match)
FACE_MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "70.0"))
