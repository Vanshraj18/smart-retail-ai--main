"""Pydantic models for request/response validation across all routers."""
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ---------- Vision ----------
class ProductClassificationResponse(BaseModel):
    category: str
    confidence: float


class FaceBox(BaseModel):
    x: int
    y: int
    w: int
    h: int


class FaceRecognitionResponse(BaseModel):
    customer_id: str
    status: str
    match_distance: float
    confidence_note: str
    face_box: FaceBox


# ---------- NLP ----------
class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Review or feedback text to analyze")


class SentimentResponse(BaseModel):
    sentiment: str
    confidence: float
    class_probabilities: Dict[str, float]


# ---------- Chatbot ----------
class ChatbotRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User's chat message")


class ChatbotResponse(BaseModel):
    reply: str
    matched_intent: str
    method: str
    confidence: float


# ---------- Dashboard ----------
class DashboardStats(BaseModel):
    total_visits: int
    returning_customers: int
    new_or_unrecognized: int
    total_reviews_analyzed: int
    sentiment_breakdown: Dict[str, int]
    total_chat_messages: int
    top_chat_intents: Dict[str, int]


class HealthResponse(BaseModel):
    status: str
    models_loaded: Dict[str, bool]
