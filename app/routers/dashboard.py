from collections import Counter

from fastapi import APIRouter, Depends

from app.config import CHAT_LOG_PATH, SENTIMENT_LOG_PATH, VISITS_LOG_PATH
from app.schemas import DashboardStats
from app.utils.auth import require_api_key
from app.utils.storage import read_rows

router = APIRouter(tags=["Dashboard"])


@router.get("/dashboard/stats", response_model=DashboardStats, dependencies=[Depends(require_api_key)])
async def dashboard_stats():
    """Aggregate visit/sentiment/chat stats for a simple frontend chart."""
    visits = read_rows(VISITS_LOG_PATH)
    reviews = read_rows(SENTIMENT_LOG_PATH)
    chats = read_rows(CHAT_LOG_PATH)

    returning = sum(1 for v in visits if v.get("status") == "returning_customer")
    new_or_unrec = sum(1 for v in visits if v.get("status") == "new_or_unrecognized")

    sentiment_counts = Counter(r.get("sentiment", "unknown") for r in reviews)
    intent_counts = Counter(c.get("matched_intent", "unknown") for c in chats)

    return DashboardStats(
        total_visits=len(visits),
        returning_customers=returning,
        new_or_unrecognized=new_or_unrec,
        total_reviews_analyzed=len(reviews),
        sentiment_breakdown=dict(sentiment_counts),
        total_chat_messages=len(chats),
        top_chat_intents=dict(intent_counts.most_common(10)),
    )
