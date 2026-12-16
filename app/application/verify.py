import numpy as np

from app.domain.errors import NotEnrolled
from app.domain.models import VerifyResult
from app.domain.policies import Thresholds, decide_verify


class VerifyUseCase:
    """1:1 verification. Used by the mobile flow (user is already authenticated)."""

    def __init__(self, engine, liveness, repo, log, thresholds: Thresholds):
        self.engine, self.liveness, self.repo, self.log = engine, liveness, repo, log
        self.t = thresholds

    def execute(self, employee_id: str, image, request_id: str = None) -> VerifyResult:
        stored = self.repo.get_embeddings(employee_id)
        if not stored:
            raise NotEnrolled(employee_id)

        face = self.engine.extract(image)
        live = self.liveness.score(image, face.bbox)
        # Embeddings are L2-normalised, so dot product == cosine similarity.
        sim = float(max(np.dot(face.embedding, s) for s in stored))
        decision, reason = decide_verify(sim, live, self.t)

        self.log.record(request_id, employee_id, "verify", decision, sim, live, reason)
        return VerifyResult(decision, sim, live, face.quality, face.model_version, reason)
