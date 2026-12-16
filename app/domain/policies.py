"""Pure decision logic. No frameworks, no I/O -> trivially unit-testable."""
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .models import Candidate, Decision


@dataclass(frozen=True)
class Thresholds:
    match: float = 0.55
    review: float = 0.45
    liveness: float = 0.70
    margin: float = 0.05        # 1:N only: best must beat runner-up by this much


def decide_verify(similarity: float, liveness: float, t: Thresholds) -> Tuple[str, Optional[str]]:
    if liveness < t.liveness:
        return Decision.NO_MATCH, "LIVENESS_FAILED"
    if similarity >= t.match:
        return Decision.MATCH, None
    if similarity >= t.review:
        return Decision.REVIEW, "LOW_CONFIDENCE"
    return Decision.NO_MATCH, "FACE_MISMATCH"


def decide_identify(
    candidates: List[Candidate], liveness: float, t: Thresholds
) -> Tuple[str, Optional[str], float, float, Optional[str]]:
    """candidates: best similarity per employee, sorted descending.
    Returns (decision, employee_id, best_sim, runner_up_sim, reason)."""
    if liveness < t.liveness:
        return Decision.NO_MATCH, None, 0.0, 0.0, "LIVENESS_FAILED"
    if not candidates:
        return Decision.NO_MATCH, None, 0.0, 0.0, "NO_CANDIDATES"

    best = candidates[0]
    runner_up = candidates[1].similarity if len(candidates) > 1 else 0.0

    if best.similarity >= t.match:
        if best.similarity - runner_up >= t.margin:
            return Decision.MATCH, best.employee_id, best.similarity, runner_up, None
        return Decision.REVIEW, best.employee_id, best.similarity, runner_up, "AMBIGUOUS"
    if best.similarity >= t.review:
        return Decision.REVIEW, best.employee_id, best.similarity, runner_up, "LOW_CONFIDENCE"
    return Decision.NO_MATCH, None, best.similarity, runner_up, "FACE_MISMATCH"
