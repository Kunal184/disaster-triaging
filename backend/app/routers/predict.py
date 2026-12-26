from datetime import datetime
from typing import Optional
from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, status
from PIL import Image, UnidentifiedImageError
import tempfile
import os

from app.schemas.predict import PredictionAPIResponse
from app.services.ml_service import PredictionService, get_prediction_service
from app.utils.file_upload import validate_uploaded_image

router = APIRouter(tags=["Predictions"])


@router.post("/predict", response_model=PredictionAPIResponse)
async def predict_endpoint(
    text_report: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
    prediction_service: PredictionService = Depends(get_prediction_service),
):
    """
    Model-Agnostic Prediction Endpoint.
    Supports: Image only, Text only, Image + Text (Multimodal).
    Returns disaster classification, priority score, level, confidence, and all class probabilities.
    """
    if not image and (not text_report or not text_report.strip()):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one input (image file or text report) must be provided for prediction.",
        )

    temp_image_path = None
    try:
        if image:
            suffix, contents = await validate_uploaded_image(image)
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                temp_image_path = tmp.name
                tmp.write(contents)

        try:
            result = prediction_service.run_prediction(
                image_input=temp_image_path,
                text_report=text_report,
            )
        except (UnidentifiedImageError, Image.DecompressionBombError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        return PredictionAPIResponse(
            incident_id=None,
            disaster_type=result["disaster_type"],
            priority_score=result["priority_score"],
            priority_level=result["priority_level"],
            confidence=result["confidence"],
            language_detected=result["language_detected"],
            class_probabilities=result["class_probabilities"],
            created_at=datetime.utcnow(),
        )

    finally:
        if temp_image_path and os.path.exists(temp_image_path):
            os.unlink(temp_image_path)
