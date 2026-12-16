from app.domain.models import IdentifyResult
from app.domain.policies import Thresholds, decide_identify


class IdentifyUseCase:
    """1:N identification. Used by kiosks."""

    def __init__(self, engine, liveness, repo, log, thresholds: Thresholds, top_k: int = 3):
        self.engine, self.liveness, self.repo, self.log = engine, liveness, repo, log
        self.t, self.top_k = thresholds, top_k

    def execute(self, image, request_id: str = None) -> IdentifyResult:
        face = self.engine.extract(image)
        live = self.liveness.score(image, face.bbox)
        candidates = self.repo.nearest_employees(face.embedding, k=self.top_k)
        decision, emp, best, runner, reason = decide_identify(candidates, live, self.t)
        self.log.record(request_id, emp, "identify", decision, best, live, reason)
        return IdentifyResult(decision, emp, best, runner, live, face.quality,
                              face.model_version, reason)
