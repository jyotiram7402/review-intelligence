import shutil
import tempfile
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from pydantic import ValidationError

from review_intel import __version__
from review_intel.api.models import AnalyzeRequest, HealthResponse
from review_intel.pipeline import ReviewIntelligencePipeline
from review_intel.schemas import IntelligenceReport, ReviewInput

AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a"})
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})

router = APIRouter()


def get_pipeline(request: Request) -> ReviewIntelligencePipeline:
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Pipeline is not ready")
    return pipeline


PipelineDependency = Annotated[ReviewIntelligencePipeline, Depends(get_pipeline)]


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(request: Request) -> HealthResponse:
    ready = getattr(request.app.state, "pipeline", None) is not None
    return HealthResponse(status="ok" if ready else "starting", version=__version__)


@router.post("/v1/reviews/analyze", response_model=IntelligenceReport, tags=["reviews"])
def analyze_reviews(payload: AnalyzeRequest, pipeline: PipelineDependency) -> IntelligenceReport:
    return pipeline.run([review.to_input() for review in payload.reviews])


@router.post("/v1/reviews/upload", response_model=IntelligenceReport, tags=["reviews"])
def analyze_upload(
    pipeline: PipelineDependency,
    review_id: Annotated[str, Form(min_length=1, max_length=128)],
    product_id: Annotated[str, Form(max_length=128)] = "general",
    text: Annotated[str | None, Form(max_length=10_000)] = None,
    rating: Annotated[float | None, Form(ge=1, le=5)] = None,
    reviewer_id: Annotated[str | None, Form(max_length=128)] = None,
    audio: Annotated[UploadFile | None, File()] = None,
    image: Annotated[UploadFile | None, File()] = None,
) -> IntelligenceReport:
    with tempfile.TemporaryDirectory(prefix="review-intel-") as workdir:
        directory = Path(workdir)
        try:
            review = ReviewInput(
                review_id=review_id,
                product_id=product_id or "general",
                text=text,
                rating=rating,
                reviewer_id=reviewer_id,
                audio_path=persist_upload(audio, directory, AUDIO_EXTENSIONS),
                image_path=persist_upload(image, directory, IMAGE_EXTENSIONS),
            )
        except ValidationError as exc:
            detail = [error["msg"] for error in exc.errors()]
            raise HTTPException(422, detail) from exc
        return pipeline.run([review])


def persist_upload(
    upload: UploadFile | None, directory: Path, allowed_extensions: frozenset[str]
) -> str | None:
    if upload is None or not upload.filename:
        return None
    suffix = Path(upload.filename).suffix.lower()
    if suffix not in allowed_extensions:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"Unsupported file type: {suffix or 'none'}"
        )
    target = directory / f"{uuid4().hex}{suffix}"
    with target.open("wb") as handle:
        shutil.copyfileobj(upload.file, handle)
    return str(target)
