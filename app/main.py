"""
Module C3 - FastAPI Gateway.

Smart Retail & Customer Intelligence Platform
Run locally with:  uvicorn app.main:app --reload
Docs available at: http://localhost:8000/docs
"""
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import chatbot, dashboard, nlp, vision
from app.schemas import HealthResponse
from app.services.pipeline import warm_up
from app.config import (
    CHATBOT_MODEL_PATH,
    FACE_RECOGNIZER_PATH,
    PRODUCT_CLASSIFIER_PATH,
    SENTIMENT_MODEL_PATH,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

app = FastAPI(
    title="AI-Powered Smart Retail & Customer Intelligence Platform",
    description=(
        "A single deployed system combining face-recognition customer analytics, "
        "product image classification, review/chat sentiment analysis, and an "
        "FAQ chatbot behind one REST API."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this for real production deployments
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(vision.router)
app.include_router(nlp.router)
app.include_router(chatbot.router)
app.include_router(dashboard.router)


@app.on_event("startup")
async def on_startup():
    warm_up()


@app.get("/", response_model=HealthResponse, tags=["Health"])
async def root():
    return HealthResponse(
        status="ok",
        models_loaded={
            "product_classifier": PRODUCT_CLASSIFIER_PATH.exists(),
            "face_recognizer": FACE_RECOGNIZER_PATH.exists(),
            "sentiment_model": SENTIMENT_MODEL_PATH.exists(),
            "chatbot_model": CHATBOT_MODEL_PATH.exists(),
        },
    )


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    return await root()
