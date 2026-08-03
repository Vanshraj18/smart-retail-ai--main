"""
Module A2 + A3 - Product image classification and face recognition/visit logging.

Design notes:
- Product classifier: a scikit-learn classifier (SVM) trained on HSV color-histogram
  features. This ships working out-of-the-box with the bundled synthetic demo dataset.
  For real accuracy, retrain using notebooks/01_image_classifier_training.py which
  shows how to swap in MobileNetV2 transfer learning (TensorFlow/Keras) once you have
  a real product-image dataset (Fashion-MNIST / Retail Product Checkout Dataset).
- Face recognition: OpenCV's built-in LBPH recognizer (opencv-contrib-python), which
  the project brief explicitly allows as the simpler alternative to dlib/face_recognition.
"""
import time
from typing import Dict, Optional

import cv2
import joblib
import numpy as np

from app.config import (
    FACE_LABELS_PATH,
    FACE_MATCH_THRESHOLD,
    FACE_RECOGNIZER_PATH,
    PRODUCT_CLASSIFIER_PATH,
    PRODUCT_LABELS_PATH,
    VISITS_LOG_PATH,
)
from app.utils import cv_utils
from app.utils.storage import append_row, now_iso


class ProductClassifierService:
    def __init__(self):
        self._model = None
        self._labels = None

    def _load(self):
        if self._model is None:
            if not PRODUCT_CLASSIFIER_PATH.exists():
                raise RuntimeError(
                    "Product classifier not found. Run `python scripts/train_all_models.py` first."
                )
            self._model = joblib.load(PRODUCT_CLASSIFIER_PATH)
            self._labels = joblib.load(PRODUCT_LABELS_PATH)

    def predict(self, image_bytes: bytes) -> Dict:
        self._load()
        img = cv_utils.read_image_from_bytes(image_bytes)
        img = cv_utils.resize_image(img, 128, 128)
        features = cv_utils.color_histogram_features(img).reshape(1, -1)
        pred_idx = self._model.predict(features)[0]
        proba = self._model.predict_proba(features)[0]
        confidence = float(np.max(proba))
        category = self._labels[pred_idx]
        return {"category": category, "confidence": round(confidence, 4)}


class FaceRecognitionService:
    def __init__(self):
        self._recognizer = None
        self._labels = None

    def _load(self):
        if self._recognizer is None:
            if not FACE_RECOGNIZER_PATH.exists():
                raise RuntimeError(
                    "Face recognizer not found. Enroll customers first via "
                    "`python scripts/train_all_models.py` (see data/sample_faces/README.md)."
                )
            self._recognizer = cv2.face.LBPHFaceRecognizer_create()
            self._recognizer.read(str(FACE_RECOGNIZER_PATH))
            self._labels = joblib.load(FACE_LABELS_PATH)

    def recognize(self, image_bytes: bytes) -> Dict:
        self._load()
        img = cv_utils.read_image_from_bytes(image_bytes)
        face_crop, box = cv_utils.crop_largest_face(img)

        label_id, distance = self._recognizer.predict(face_crop)
        is_known = distance <= FACE_MATCH_THRESHOLD
        customer_id = self._labels.get(label_id, "unknown") if is_known else "unknown"
        status = "returning_customer" if is_known else "new_or_unrecognized"

        append_row(
            VISITS_LOG_PATH,
            {
                "timestamp": now_iso(),
                "customer_id": customer_id,
                "status": status,
                "match_distance": round(float(distance), 2),
                "box": str(box),
            },
        )

        return {
            "customer_id": customer_id,
            "status": status,
            "match_distance": round(float(distance), 2),
            "confidence_note": "Lower match_distance = stronger match (LBPH).",
            "face_box": {"x": box[0], "y": box[1], "w": box[2], "h": box[3]},
        }


product_classifier_service = ProductClassifierService()
face_recognition_service = FaceRecognitionService()
