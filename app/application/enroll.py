import numpy as np

from app.domain.errors import FaceError
from app.domain.models import EnrollResult
from app.domain.policies import Thresholds


class EnrollUseCase:
    def __init__(self, engine, liveness, repo, log, thresholds: Thresholds,
                 min_images: int, max_images: int, consistency_min: float):
        self.engine, self.liveness, self.repo, self.log = engine, liveness, repo, log
        self.t = thresholds
        self.min_images, self.max_images = min_images, max_images
        self.consistency_min = consistency_min

    def execute(self, employee_id: str, images: list, request_id: str = None) -> EnrollResult:
        if not (self.min_images <= len(images) <= self.max_images):
            raise FaceError("INVALID_IMAGE_COUNT",
                            f"Send between {self.min_images} and {self.max_images} images", 422)

        faces = []
        for i, img in enumerate(images, start=1):
            try:
                face = self.engine.extract(img)
                live = self.liveness.score(img, face.bbox)
            except FaceError as e:
                raise FaceError(e.code, f"Image {i}: {e.message}", e.status)
            if live < self.t.liveness:
                raise FaceError("LIVENESS_FAILED", f"Image {i}: liveness check failed", 422)
            faces.append(face)

        embs = np.stack([f.embedding for f in faces])
        sims = embs @ embs.T
        off_diag = sims[~np.eye(len(faces), dtype=bool)]
        if off_diag.min() < self.consistency_min:
            raise FaceError("INCONSISTENT_IMAGES",
                            "Images do not appear to be the same person. Retake the photos.", 422)

        # Buddy-punch protection: the same face must not already belong to someone else.
        for e in embs:
            near = self.repo.nearest_employees(e, k=1, exclude_employee=employee_id)
            if near and near[0].similarity >= self.t.match:
                self.log.record(request_id, employee_id, "enroll", "REJECTED",
                                near[0].similarity, None, "DUPLICATE_IDENTITY")
                raise FaceError("DUPLICATE_IDENTITY",
                                "This face is already enrolled under a different employee", 409)

        version = faces[0].model_version
        self.repo.replace_employee(
            employee_id, [(f.embedding, f.quality, f.model_version) for f in faces])
        avg_q = float(np.mean([f.quality for f in faces]))
        self.log.record(request_id, employee_id, "enroll", "ENROLLED", None, None, None)
        return EnrollResult(employee_id, len(faces), avg_q, version)
