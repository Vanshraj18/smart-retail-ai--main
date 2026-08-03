"""
Module A1 - OpenCV Basics
Reusable preprocessing / computer-vision helper functions.

Covers: grayscale, resize, blur, Canny edge detection, and Haar-cascade
face bounding boxes, as required by the syllabus mapping in the project brief.
"""
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from app.config import HAAR_CASCADE_PATH


def read_image_from_bytes(data: bytes) -> np.ndarray:
    """Decode raw image bytes (as received from an UploadFile) into a BGR numpy array."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Make sure the file is a valid image (jpg/png).")
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize_image(img: np.ndarray, width: int = 224, height: int = 224) -> np.ndarray:
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def gaussian_blur(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    ksize = ksize if ksize % 2 == 1 else ksize + 1
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def canny_edges(img: np.ndarray, low: int = 100, high: int = 200) -> np.ndarray:
    gray = to_grayscale(img) if len(img.shape) == 3 else img
    return cv2.Canny(gray, low, high)


def _get_face_cascade() -> cv2.CascadeClassifier:
    """
    Loads the Haar cascade for face detection. Falls back to the copy bundled
    with cv2 if a local copy hasn't been placed in models/ yet.
    """
    if HAAR_CASCADE_PATH.exists():
        cascade = cv2.CascadeClassifier(str(HAAR_CASCADE_PATH))
    else:
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if cascade.empty():
        raise RuntimeError("Failed to load Haar cascade for face detection.")
    return cascade


def detect_faces(img: np.ndarray, scale_factor: float = 1.1, min_neighbors: int = 5) -> List[Tuple[int, int, int, int]]:
    """Returns a list of (x, y, w, h) bounding boxes for detected faces."""
    cascade = _get_face_cascade()
    gray = to_grayscale(img)
    gray = cv2.equalizeHist(gray)
    faces = cascade.detectMultiScale(
        gray, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=(60, 60)
    )
    return [tuple(map(int, f)) for f in faces]


def crop_largest_face(img: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Detects all faces and returns the largest one cropped (grayscale), plus its box."""
    faces = detect_faces(img)
    if not faces:
        raise ValueError("No face detected in the image.")
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    gray = to_grayscale(img)
    face_crop = gray[y : y + h, x : x + w]
    face_crop = cv2.resize(face_crop, (200, 200))
    return face_crop, (x, y, w, h)


def draw_bounding_boxes(img: np.ndarray, boxes: List[Tuple[int, int, int, int]], color=(0, 255, 0)) -> np.ndarray:
    out = img.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
    return out


def color_histogram_features(img: np.ndarray, bins: int = 32) -> np.ndarray:
    """
    Lightweight, dependency-free feature extractor used by the demo product
    classifier (color histogram in HSV space). Swap this out for a MobileNetV2
    embedding (see notebooks/01_image_classifier_training.py) for production accuracy.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [bins, bins, bins], [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist
