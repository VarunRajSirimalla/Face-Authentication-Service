from datetime import datetime
from typing import Optional

from pydantic import BaseModel


class VerifyResponse(BaseModel):
    request_id: str
    decision: str                       # MATCH | REVIEW | NO_MATCH
    similarity: float
    liveness_score: float
    face_quality: float
    model_version: str
    reason: Optional[str] = None


class IdentifyResponse(BaseModel):
    request_id: str
    decision: str
    employee_id: Optional[str] = None
    similarity: float
    runner_up_similarity: float
    liveness_score: float
    face_quality: float
    model_version: str
    reason: Optional[str] = None


class EnrollResponse(BaseModel):
    request_id: str
    employee_id: str
    templates_stored: int
    average_quality: float
    model_version: str


class StatusResponse(BaseModel):
    employee_id: str
    template_count: int
    model_version: str
    enrolled_at: datetime
    average_quality: Optional[float] = None


class DeleteResponse(BaseModel):
    request_id: str
    employee_id: str
    templates_deleted: int


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    request_id: Optional[str] = None
    error: ErrorBody
