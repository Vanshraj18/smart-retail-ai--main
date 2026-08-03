from fastapi import APIRouter, Depends, HTTPException

from app.schemas import SentimentRequest, SentimentResponse
from app.services.nlp_service import sentiment_service
from app.utils.auth import require_api_key

router = APIRouter(tags=["NLP"])


@router.post("/analyze-sentiment", response_model=SentimentResponse, dependencies=[Depends(require_api_key)])
async def analyze_sentiment(payload: SentimentRequest):
    """Text -> returns sentiment (Positive/Negative/Neutral) + confidence."""
    try:
        return sentiment_service.predict(payload.text)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
