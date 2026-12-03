from typing import Literal
from pydantic import BaseModel, Field


class ClassScore(BaseModel):
    label: str
    probability: float = Field(ge=0, le=1)


class Prediction(BaseModel):
    request_id: str
    created_at: str
    image_sha256: str
    model_sha256: str
    predicted_class: str
    decision: Literal['accepted', 'abstained']
    confidence: float = Field(ge=0, le=1)
    normalized_entropy: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    temperature: float = Field(gt=0)
    top_predictions: list[ClassScore]
    latency_ms: float = Field(ge=0)
    probabilities: list[float] = Field(default_factory=list)
    classes: list[str] = Field(default_factory=list)
    policy_sha256: str | None = None
    calibration_sha256: str | None = None
    policy_method: str = 'full'
    explanation_scope: str | None = None
    heatmap_png: str | None = None
    acceptance_score: float | None = Field(default=None,allow_inf_nan=False)
    acceptance_threshold: float | None = Field(default=None,allow_inf_nan=False)
    acceptance_method: str | None = None
    research_stage: str | None = None
