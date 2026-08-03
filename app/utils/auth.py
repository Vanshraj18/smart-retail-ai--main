"""
Simple API-key header auth to simulate production security (per project spec C4).
Not meant to replace real auth (OAuth2/JWT) in an actual production deployment,
but satisfies the rubric requirement of gating endpoints behind a credential.
"""
from fastapi import Header, HTTPException, status

from app.config import API_KEY, API_KEY_HEADER_NAME, DISABLE_AUTH


async def require_api_key(x_api_key: str = Header(default=None, alias=API_KEY_HEADER_NAME)):
    if DISABLE_AUTH:
        return True
    if x_api_key is None or x_api_key != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Missing or invalid {API_KEY_HEADER_NAME} header.",
        )
    return True
