from fastapi import APIRouter, Depends, HTTPException

from app.schemas import ChatbotRequest, ChatbotResponse
from app.services.chatbot_service import chatbot_service
from app.utils.auth import require_api_key

router = APIRouter(tags=["Chatbot"])


@router.post("/chatbot", response_model=ChatbotResponse, dependencies=[Depends(require_api_key)])
async def chatbot_endpoint(payload: ChatbotRequest):
    """Message -> returns bot reply (rule-based first, ML intent-classifier fallback)."""
    try:
        return chatbot_service.reply(payload.message)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
