from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.schemas import FaceRecognitionResponse, ProductClassificationResponse
from app.services.cv_service import face_recognition_service, product_classifier_service
from app.utils.auth import require_api_key

router = APIRouter(tags=["Computer Vision"])

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}


def _validate_image(file: UploadFile):
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail=f"Unsupported file type: {file.content_type}. Use JPEG or PNG.")


@router.post("/classify-product", response_model=ProductClassificationResponse, dependencies=[Depends(require_api_key)])
async def classify_product(file: UploadFile = File(...)):
    """Upload a product image -> returns predicted category + confidence."""
    _validate_image(file)
    image_bytes = await file.read()
    try:
        return product_classifier_service.predict(image_bytes)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/recognize-face", response_model=FaceRecognitionResponse, dependencies=[Depends(require_api_key)])
async def recognize_face(file: UploadFile = File(...)):
    """Upload a face image -> returns customer ID/status and logs the visit."""
    _validate_image(file)
    image_bytes = await file.read()
    try:
        return face_recognition_service.recognize(image_bytes)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
