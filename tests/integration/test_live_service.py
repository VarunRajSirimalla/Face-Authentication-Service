"""Run against a live stack:  docker compose up -d  &&  pytest -m integration
Needs tests/data/person1_{1,2,3}.jpg (3 photos of one person)."""
import os
from pathlib import Path

import httpx
import pytest

BASE = os.getenv("FACE_URL", "http://localhost:8000")
KEY = {"X-API-Key": os.getenv("FACE_API_KEY", "change-me-long-random-key")}
DATA = Path(__file__).parent.parent / "data"

pytestmark = pytest.mark.integration


@pytest.mark.skipif(not (DATA / "person1_1.jpg").exists(), reason="sample photos missing")
def test_enroll_verify_delete_roundtrip():
    emp = "IT-EMP-1"
    files = [("images", (f"{i}.jpg", (DATA / f"person1_{i}.jpg").read_bytes(), "image/jpeg"))
             for i in (1, 2, 3)]
    with httpx.Client(base_url=BASE, headers=KEY, timeout=30) as c:
        assert c.post("/v1/faces/enroll", data={"employee_id": emp}, files=files).status_code == 200
        r = c.post("/v1/faces/verify", data={"employee_id": emp},
                   files={"image": ("v.jpg", (DATA / "person1_1.jpg").read_bytes(), "image/jpeg")})
        assert r.json()["decision"] == "MATCH"
        assert c.delete(f"/v1/faces/{emp}").status_code == 200
