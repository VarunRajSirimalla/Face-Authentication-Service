import logging

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from app.domain.errors import FaceError
from app.domain.models import FaceData

log = logging.getLogger("face.engine")


class InsightFaceEngine:
    """Detector (SCRFD) + embedder (ArcFace) behind the FaceEngine port."""

    def __init__(self, settings):
        self.s = settings
        self.model_version = settings.model_version
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if settings.use_gpu else ["CPUExecutionProvider"])
        self.app = FaceAnalysis(name=settings.model_name, root=settings.model_dir,
                                providers=providers,
                                allowed_modules=["detection", "recognition"])
        self.app.prepare(ctx_id=0 if settings.use_gpu else -1,
                         det_size=(settings.det_size, settings.det_size))
        log.info("InsightFace '%s' loaded (gpu=%s)", settings.model_name, settings.use_gpu)

    def extract(self, image_bgr: np.ndarray) -> FaceData:
        faces = self.app.get(image_bgr)
        if len(faces) == 0:
            raise FaceError("NO_FACE", "No face detected")

        def area(face):
            bx1, by1, bx2, by2 = face.bbox
            return float((bx2 - bx1) * (by2 - by1))

        faces = sorted(faces, key=area, reverse=True)
        if len(faces) > 1:
            ratio = self.s.multi_face_dominance
            # Ignore bystanders only when the main face clearly dominates the frame.
            if ratio <= 0 or area(faces[0]) < ratio * area(faces[1]):
                raise FaceError("MULTIPLE_FACES", "More than one face in the frame")

        f = faces[0]
        x1, y1, x2, y2 = [float(v) for v in f.bbox]
        if min(x2 - x1, y2 - y1) < self.s.min_face_px:
            raise FaceError("FACE_TOO_SMALL", "Move closer to the camera")
        if float(f.det_score) < self.s.min_det_score:
            raise FaceError("LOW_QUALITY", "Face not clear enough (lighting/angle)")

        h, w = image_bgr.shape[:2]
        crop = image_bgr[max(0, int(y1)):min(h, int(y2)), max(0, int(x1)):min(w, int(x2))]
        if crop.size:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if cv2.Laplacian(gray, cv2.CV_64F).var() < self.s.min_sharpness:
                raise FaceError("LOW_QUALITY", "Image is blurry, hold the phone steady")

        return FaceData(embedding=f.normed_embedding.astype(np.float32),
                        bbox=(x1, y1, x2, y2),
                        quality=float(f.det_score),
                        model_version=self.model_version)
