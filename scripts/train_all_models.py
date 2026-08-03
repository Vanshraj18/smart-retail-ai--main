"""
Trains and serializes all four models used by the platform:
  1. Product image classifier   -> models/product_classifier.pkl (+ product_labels.pkl)
  2. Face recognizer (LBPH)     -> models/face_recognizer.yml (+ face_labels.pkl)   [optional]
  3. Sentiment analysis model   -> models/sentiment_model.pkl (+ sentiment_vectorizer.pkl)
  4. Chatbot intent classifier  -> models/chatbot_model.pkl (+ chatbot_vectorizer.pkl)

Run `python scripts/generate_sample_data.py` first if data/ is empty.
Usage: python scripts/train_all_models.py
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.config import (  # noqa: E402
    CHATBOT_MODEL_PATH,
    CHATBOT_VECTORIZER_PATH,
    DATA_DIR,
    FACE_LABELS_PATH,
    FACE_RECOGNIZER_PATH,
    HAAR_CASCADE_PATH,
    INTENTS_PATH,
    MODELS_DIR,
    PRODUCT_CLASSIFIER_PATH,
    PRODUCT_LABELS_PATH,
    SENTIMENT_MODEL_PATH,
    SENTIMENT_VECTORIZER_PATH,
)
from app.utils import cv_utils  # noqa: E402
from app.utils.text_utils import basic_normalize, clean_text  # noqa: E402

MODELS_DIR.mkdir(exist_ok=True)


def ensure_haar_cascade_copied():
    """Copy the bundled Haar cascade into models/ for a fully self-contained repo."""
    src = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if src.exists() and not HAAR_CASCADE_PATH.exists():
        shutil.copy(src, HAAR_CASCADE_PATH)
        print(f"[ok] Copied Haar cascade -> {HAAR_CASCADE_PATH}")


# ---------------------------------------------------------------------------
# 1. Product image classifier (Module A2)
# ---------------------------------------------------------------------------
def train_product_classifier():
    products_dir = DATA_DIR / "products"
    if not products_dir.exists() or not any(products_dir.iterdir()):
        print("[skip] No data/products/ found. Run scripts/generate_sample_data.py first.")
        return

    categories = sorted([d.name for d in products_dir.iterdir() if d.is_dir()])
    if not categories:
        print("[skip] No category folders found under data/products/.")
        return

    X, y = [], []
    for label_idx, category in enumerate(categories):
        for img_path in (products_dir / category).glob("*"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img = cv_utils.resize_image(img, 128, 128)
            X.append(cv_utils.color_histogram_features(img))
            y.append(label_idx)

    X, y = np.array(X), np.array(y)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    clf = SVC(kernel="rbf", probability=True, C=10, gamma="scale", random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"[ok] Product classifier trained. Test accuracy: {acc:.3f}")
    print(classification_report(y_test, preds, target_names=categories, zero_division=0))

    joblib.dump(clf, PRODUCT_CLASSIFIER_PATH)
    joblib.dump(categories, PRODUCT_LABELS_PATH)
    print(f"[ok] Saved -> {PRODUCT_CLASSIFIER_PATH}, {PRODUCT_LABELS_PATH}")


# ---------------------------------------------------------------------------
# 2. Face recognizer (Module A3) - only if the user enrolled real photos
# ---------------------------------------------------------------------------
def train_face_recognizer():
    ensure_haar_cascade_copied()
    faces_dir = DATA_DIR / "sample_faces"
    customer_dirs = [d for d in faces_dir.iterdir() if d.is_dir()] if faces_dir.exists() else []

    if not customer_dirs:
        print("[skip] No enrolled customers found under data/sample_faces/<customer_id>/. "
              "See data/sample_faces/README.md to enroll real, consenting photos.")
        return

    face_samples, labels = [], []
    label_map = {}
    for label_id, customer_dir in enumerate(sorted(customer_dirs)):
        label_map[label_id] = customer_dir.name
        img_paths = list(customer_dir.glob("*.jpg")) + list(customer_dir.glob("*.png")) + list(customer_dir.glob("*.jpeg"))
        for img_path in img_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            try:
                face_crop, _ = cv_utils.crop_largest_face(img)
            except ValueError:
                print(f"  (no face detected in {img_path.name}, skipping)")
                continue
            face_samples.append(face_crop)
            labels.append(label_id)

    if not face_samples:
        print("[skip] No detectable faces found in enrolled photos. Face recognizer not trained.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(face_samples, np.array(labels))
    recognizer.write(str(FACE_RECOGNIZER_PATH))
    joblib.dump(label_map, FACE_LABELS_PATH)
    print(f"[ok] Face recognizer trained on {len(face_samples)} face samples across "
          f"{len(label_map)} customers -> {FACE_RECOGNIZER_PATH}")


# ---------------------------------------------------------------------------
# 3. Sentiment model (Module B1 + B2)
# ---------------------------------------------------------------------------
def train_sentiment_model():
    reviews_path = DATA_DIR / "reviews.csv"
    if not reviews_path.exists():
        print("[skip] No data/reviews.csv found. Run scripts/generate_sample_data.py first.")
        return

    df = pd.read_csv(reviews_path)
    df["cleaned"] = df["review"].astype(str).apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["cleaned"], df["sentiment"], test_size=0.2, random_state=42, stratify=df["sentiment"]
    )

    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000, C=5, random_state=42)
    clf.fit(X_train_vec, y_train)
    preds = clf.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    print(f"[ok] Sentiment model trained. Test accuracy: {acc:.3f}")
    print(classification_report(y_test, preds, zero_division=0))

    joblib.dump(clf, SENTIMENT_MODEL_PATH)
    joblib.dump(vectorizer, SENTIMENT_VECTORIZER_PATH)
    print(f"[ok] Saved -> {SENTIMENT_MODEL_PATH}, {SENTIMENT_VECTORIZER_PATH}")


# ---------------------------------------------------------------------------
# 4. Chatbot intent classifier (Module B3)
# ---------------------------------------------------------------------------
def train_chatbot_model():
    if not INTENTS_PATH.exists():
        print("[skip] No data/intents.json found. Run scripts/generate_sample_data.py first.")
        return

    with open(INTENTS_PATH, "r", encoding="utf-8") as f:
        intents = json.load(f)["intents"]

    texts, tags = [], []
    for intent in intents:
        for pattern in intent["patterns"]:
            texts.append(basic_normalize(pattern))
            tags.append(intent["tag"])

    if len(set(tags)) < 2:
        print("[skip] Not enough intent variety to train a classifier.")
        return

    vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(texts)

    clf = LogisticRegression(max_iter=1000, C=5, random_state=42)
    clf.fit(X, tags)
    train_acc = accuracy_score(tags, clf.predict(X))
    print(f"[ok] Chatbot intent classifier trained. Train accuracy: {train_acc:.3f} "
          f"({len(set(tags))} intents, {len(texts)} patterns)")

    joblib.dump(clf, CHATBOT_MODEL_PATH)
    joblib.dump(vectorizer, CHATBOT_VECTORIZER_PATH)
    print(f"[ok] Saved -> {CHATBOT_MODEL_PATH}, {CHATBOT_VECTORIZER_PATH}")


if __name__ == "__main__":
    print("=" * 70)
    print("Training all models for the Smart Retail & Customer Intelligence Platform")
    print("=" * 70)
    train_product_classifier()
    print("-" * 70)
    train_face_recognizer()
    print("-" * 70)
    train_sentiment_model()
    print("-" * 70)
    train_chatbot_model()
    print("=" * 70)
    print("Done. Start the API with: uvicorn app.main:app --reload")
