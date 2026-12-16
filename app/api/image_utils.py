import cv2
import numpy as np

from app.domain.errors import FaceError


def decode_image(data: bytes, max_bytes: int, max_side: int) -> np.ndarray:
    if not data:
        raise FaceError("EMPTY_FRAME", "Empty image")
    if len(data) > max_bytes:
        raise FaceError("IMAGE_TOO_LARGE", f"Image exceeds {max_bytes} bytes", 413)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FaceError("INVALID_IMAGE", "File is not a readable image")
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest > max_side:
        scale = max_side / longest
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img
