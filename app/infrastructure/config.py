from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://face:face@localhost:5432/face"
    api_keys: str = "dev-key"

    model_name: str = "buffalo_l"
    model_version: str = "buffalo_l-1"
    model_dir: str = "./models"
    use_gpu: bool = False
    det_size: int = 640

    max_image_bytes: int = 3_000_000
    max_image_side: int = 1280
    min_face_px: int = 80
    min_det_score: float = 0.80
    min_sharpness: float = 40.0
    multi_face_dominance: float = 3.0

    threshold_match: float = 0.55
    threshold_review: float = 0.45
    threshold_liveness: float = 0.70
    threshold_margin: float = 0.05

    enroll_min_images: int = 3
    enroll_max_images: int = 5
    enroll_consistency_min: float = 0.50

    liveness_provider: str = "disabled"      # disabled | onnx
    liveness_model_path: str = "./models/antispoof/MiniFASNetV2.onnx"
    liveness_crop_scale: float = 2.7
    liveness_model_path_2: str = ""          # optional second model (MiniFASNetV1SE)
    liveness_crop_scale_2: float = 4.0

    log_retention_days: int = 90

    @property
    def api_key_list(self) -> List[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
