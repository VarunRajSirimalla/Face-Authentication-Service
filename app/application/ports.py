"""Interfaces the use cases depend on. Infrastructure implements them."""
from typing import List, Optional, Protocol, Sequence, Tuple

import numpy as np

from app.domain.models import Candidate, FaceData


class FaceEngine(Protocol):
    model_version: str

    def extract(self, image_bgr: np.ndarray) -> FaceData:
        """Detect exactly one acceptable face and embed it. Raises FaceError."""


class LivenessChecker(Protocol):
    name: str

    def score(self, image_bgr: np.ndarray, bbox: Tuple[float, float, float, float]) -> float:
        """Return probability in [0,1] that the face is a live person."""


class TemplateRepository(Protocol):
    def replace_employee(self, employee_id: str,
                         templates: Sequence[Tuple[np.ndarray, float, str]]) -> None: ...
    def get_embeddings(self, employee_id: str) -> List[np.ndarray]: ...
    def nearest_employees(self, embedding: np.ndarray, k: int,
                          exclude_employee: Optional[str] = None) -> List[Candidate]: ...
    def info(self, employee_id: str) -> Optional[dict]: ...
    def delete_employee(self, employee_id: str) -> int: ...
    def ping(self) -> bool: ...


class EventLog(Protocol):
    def record(self, request_id: Optional[str], employee_id: Optional[str], endpoint: str,
               decision: str, similarity: Optional[float], liveness: Optional[float],
               reason: Optional[str]) -> None: ...
    def purge_older_than(self, days: int) -> int: ...
