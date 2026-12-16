"""Liveness adapters.

DisabledLiveness  -> DEV ONLY. Accepts everything. Never run in production.
OnnxAntiSpoof     -> passive anti-spoofing with a MiniFASNet ONNX model
                     (Silent-Face-Anti-Spoofing, converted to ONNX).

Assumptions for OnnxAntiSpoof (verify against YOUR converted model):
  * input : 1x3x80x80 float32, BGR, pixel range 0..255 (no mean/std)
  * output: 3 logits; softmax index 1 == "real face"
  * crop  : face box expanded by `crop_scale` (2.7 for MiniFASNetV2)
If your model differs, only this file changes.
"""
import logging
from typing import List, Tuple

import cv2
import numpy as np

log = logging.getLogger("face.liveness")


class DisabledLiveness:
    name = "disabled"

    def __init__(self):
        log.warning("LIVENESS IS DISABLED - photo/video spoofing will NOT be detected. "
                    "Development use only.")

    def score(self, image_bgr, bbox) -> float:
        return 1.0


def crop_like_official(img: np.ndarray, bbox_xyxy: Tuple[float, float, float, float],
                       scale: float, out: int = 80) -> np.ndarray:
    """Exact port of Silent-Face CropImage: the enlarged box is SHIFTED to stay inside the
    image (not clipped), so the crop keeps its aspect ratio."""
    src_h, src_w = img.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    x, y = int(x1), int(y1)
    box_w, box_h = int(x2 - x1 + 1), int(y2 - y1 + 1)

    scale = min((src_h - 1) / box_h, min((src_w - 1) / box_w, scale))
    new_w, new_h = box_w * scale, box_h * scale
    cx, cy = box_w / 2 + x, box_h / 2 + y
    lx, ly = cx - new_w / 2, cy - new_h / 2
    rx, ry = cx + new_w / 2, cy + new_h / 2

    if lx < 0:
        rx -= lx
        lx = 0
    if ly < 0:
        ry -= ly
        ly = 0
    if rx > src_w - 1:
        lx -= rx - src_w + 1
        rx = src_w - 1
    if ry > src_h - 1:
        ly -= ry - src_h + 1
        ry = src_h - 1

    lx, ly, rx, ry = int(lx), int(ly), int(rx), int(ry)
    return cv2.resize(img[ly:ry + 1, lx:rx + 1], (out, out))


class OnnxAntiSpoof:
    name = "onnx"

    def __init__(self, models: List[Tuple[str, float]], use_gpu: bool = False):
        import onnxruntime as ort
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if use_gpu else ["CPUExecutionProvider"])
        self.models = []
        for path, scale in models:
            sess = ort.InferenceSession(path, providers=providers)
            self.models.append((sess, sess.get_inputs()[0].name, scale))
            log.info("Anti-spoof model loaded: %s (crop scale %.1f)", path, scale)

    def score(self, image_bgr, bbox) -> float:
        probs = []
        for sess, input_name, scale in self.models:
            crop = crop_like_official(image_bgr, bbox, scale).astype(np.float32)
            blob = np.transpose(crop, (2, 0, 1))[None]
            logits = sess.run(None, {input_name: blob})[0][0]
            e = np.exp(logits - logits.max())
            probs.append(float((e / e.sum())[1]))          # index 1 = real face
        return float(np.mean(probs))


def build_liveness(settings):
    if settings.liveness_provider == "onnx":
        models = [(settings.liveness_model_path, settings.liveness_crop_scale)]
        if settings.liveness_model_path_2:
            models.append((settings.liveness_model_path_2, settings.liveness_crop_scale_2))
        return OnnxAntiSpoof(models, settings.use_gpu)
    return DisabledLiveness()
