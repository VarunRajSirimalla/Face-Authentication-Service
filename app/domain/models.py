from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


class Decision:
    MATCH = "MATCH"
    REVIEW = "REVIEW"
    NO_MATCH = "NO_MATCH"


@dataclass(frozen=True)
class FaceData:
    embedding: np.ndarray            # L2-normalised, float32, shape (512,)
    bbox: Tuple[float, float, float, float]   # x1, y1, x2, y2
    quality: float
    model_version: str


@dataclass(frozen=True)
class Candidate:
    employee_id: str
    similarity: float


@dataclass(frozen=True)
class VerifyResult:
    decision: str
    similarity: float
    liveness_score: float
    face_quality: float
    model_version: str
    reason: Optional[str] = None


@dataclass(frozen=True)
class IdentifyResult:
    decision: str
    employee_id: Optional[str]
    similarity: float
    runner_up_similarity: float
    liveness_score: float
    face_quality: float
    model_version: str
    reason: Optional[str] = None


@dataclass(frozen=True)
class EnrollResult:
    employee_id: str
    templates_stored: int
    average_quality: float
    model_version: str
