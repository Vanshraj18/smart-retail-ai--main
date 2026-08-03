"""
Automated tests for all API endpoints (Day 8 deliverable).
Run with: pytest tests/ -v

Uses DISABLE_AUTH=true (set below before importing the app) so tests don't
need to juggle the API key header for every request; a separate test class
verifies auth is enforced when it's enabled.
"""
import io
import os

os.environ["DISABLE_AUTH"] = "true"

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _sample_image_bytes() -> bytes:
    """Builds a tiny in-memory PNG so tests don't depend on repo image files."""
    import cv2
    import numpy as np

    img = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


class TestHealth:
    def test_root(self):
        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_health(self):
        resp = client.get("/health")
        assert resp.status_code == 200


class TestSentiment:
    def test_positive_review(self):
        resp = client.post("/analyze-sentiment", json={"text": "I absolutely love this product, amazing quality!"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["sentiment"] == "Positive"
        assert 0.0 <= body["confidence"] <= 1.0

    def test_negative_review(self):
        resp = client.post("/analyze-sentiment", json={"text": "Terrible quality, complete waste of money."})
        assert resp.status_code == 200
        assert resp.json()["sentiment"] == "Negative"

    def test_empty_text_rejected(self):
        resp = client.post("/analyze-sentiment", json={"text": ""})
        assert resp.status_code == 422


class TestChatbot:
    def test_store_hours(self):
        resp = client.post("/chatbot", json={"message": "what are your store hours"})
        assert resp.status_code == 200
        assert resp.json()["matched_intent"] == "store_hours"

    def test_return_policy(self):
        resp = client.post("/chatbot", json={"message": "I want to return my order"})
        assert resp.status_code == 200
        assert resp.json()["matched_intent"] == "return_policy"

    def test_gibberish_falls_back(self):
        resp = client.post("/chatbot", json={"message": "asdkqjwe xyzxyz random"})
        assert resp.status_code == 200
        assert resp.json()["matched_intent"] == "fallback"


class TestProductClassification:
    def test_classify_returns_category(self):
        img_bytes = _sample_image_bytes()
        resp = client.post(
            "/classify-product",
            files={"file": ("test.png", io.BytesIO(img_bytes), "image/png")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["category"] in ["shoes", "bags", "electronics", "clothing", "groceries"]
        assert 0.0 <= body["confidence"] <= 1.0

    def test_rejects_bad_content_type(self):
        resp = client.post(
            "/classify-product",
            files={"file": ("test.txt", io.BytesIO(b"not an image"), "text/plain")},
        )
        assert resp.status_code == 415


class TestFaceRecognition:
    def test_no_face_in_random_noise_returns_400(self):
        # Random noise contains no real face -> should be a 400, not a crash.
        img_bytes = _sample_image_bytes()
        resp = client.post(
            "/recognize-face",
            files={"file": ("test.png", io.BytesIO(img_bytes), "image/png")},
        )
        assert resp.status_code in (400, 503)  # 503 if no face model trained yet


class TestDashboard:
    def test_stats_shape(self):
        resp = client.get("/dashboard/stats")
        assert resp.status_code == 200
        body = resp.json()
        for key in ["total_visits", "returning_customers", "total_reviews_analyzed", "total_chat_messages"]:
            assert key in body


class TestAuth:
    def test_auth_enforced_when_enabled(self, monkeypatch):
        import app.utils.auth as auth_module

        monkeypatch.setattr(auth_module, "DISABLE_AUTH", False)
        resp = client.post("/chatbot", json={"message": "hello"})
        assert resp.status_code == 401

    def test_valid_api_key_accepted(self, monkeypatch):
        import app.utils.auth as auth_module

        monkeypatch.setattr(auth_module, "DISABLE_AUTH", False)
        resp = client.post(
            "/chatbot",
            json={"message": "hello"},
            headers={"x-api-key": auth_module.API_KEY},
        )
        assert resp.status_code == 200
