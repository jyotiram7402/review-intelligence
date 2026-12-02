from pydantic import BaseModel, ConfigDict, Field

from review_intel.schemas import ReviewInput


class ReviewPayload(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    review_id: str = Field(min_length=1, max_length=128)
    product_id: str = Field(default="general", min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=10_000)
    rating: float | None = Field(default=None, ge=1, le=5)
    reviewer_id: str | None = Field(default=None, max_length=128)

    def to_input(self) -> ReviewInput:
        return ReviewInput(**self.model_dump())


class AnalyzeRequest(BaseModel):
    reviews: list[ReviewPayload] = Field(min_length=1, max_length=1000)


class HealthResponse(BaseModel):
    status: str
    version: str
