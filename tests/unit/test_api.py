import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.application.enroll import EnrollUseCase
from app.application.identify import IdentifyUseCase
from app.application.manage import ManageUseCase
from app.application.verify import VerifyUseCase
from app.container import Container
from app.domain.policies import Thresholds
from app.infrastructure.config import Settings
from app.main import create_app
from tests.fakes import FakeEngine, FakeLiveness, FakeLog, FakeRepo, unit

KEY = {"X-API-Key": "test-key"}
EMB = unit(np.random.default_rng(1).normal(size=512))


def jpeg():
    ok, buf = cv2.imencode(".jpg", np.full((200, 200, 3), 128, np.uint8))
    return buf.tobytes()


def client(engine=None):
    s = Settings(api_keys="test-key")
    t, repo, log = Thresholds(), FakeRepo(), FakeLog()
    eng, live = engine or FakeEngine(embedding=EMB), FakeLiveness()
    c = Container(settings=s, repo=repo,
                  enroll=EnrollUseCase(eng, live, repo, log, t, 3, 5, 0.5),
                  verify=VerifyUseCase(eng, live, repo, log, t),
                  identify=IdentifyUseCase(eng, live, repo, log, t),
                  manage=ManageUseCase(repo, log), liveness_name="fake")
    return TestClient(create_app(c), raise_server_exceptions=False)


def test_requires_api_key():
    r = client().post("/v1/faces/verify", data={"employee_id": "E1"},
                      files={"image": ("a.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 401 and r.json()["error"]["code"] == "UNAUTHORIZED"


def test_enroll_verify_status_delete_flow():
    c = client()
    files = [("images", (f"{i}.jpg", jpeg(), "image/jpeg")) for i in range(3)]
    r = c.post("/v1/faces/enroll", headers=KEY, data={"employee_id": "E1"}, files=files)
    assert r.status_code == 200 and r.json()["templates_stored"] == 3

    r = c.post("/v1/faces/verify", headers=KEY, data={"employee_id": "E1"},
               files={"image": ("a.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 200 and r.json()["decision"] == "MATCH"
    assert r.headers["X-Request-ID"] == r.json()["request_id"]

    assert c.get("/v1/faces/E1", headers=KEY).json()["template_count"] == 3
    assert c.delete("/v1/faces/E1", headers=KEY).json()["templates_deleted"] == 3
    assert c.get("/v1/faces/E1", headers=KEY).status_code == 404


def test_verify_not_enrolled_is_404_with_code():
    r = client().post("/v1/faces/verify", headers=KEY, data={"employee_id": "ghost"},
                      files={"image": ("a.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 404 and r.json()["error"]["code"] == "NOT_ENROLLED"


def test_garbage_upload_is_clean_error_not_500():
    r = client().post("/v1/faces/verify", headers=KEY, data={"employee_id": "E1"},
                      files={"image": ("a.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 422 and r.json()["error"]["code"] == "INVALID_IMAGE"


def test_empty_file_and_missing_fields():
    c = client()
    r = c.post("/v1/faces/verify", headers=KEY, data={"employee_id": "E1"},
               files={"image": ("a.jpg", b"", "image/jpeg")})
    assert r.json()["error"]["code"] == "EMPTY_FRAME"
    r = c.post("/v1/faces/verify", headers=KEY, data={"employee_id": "E1"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "INVALID_REQUEST"


def test_health_and_metrics_open():
    c = client()
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/metrics").status_code == 200
