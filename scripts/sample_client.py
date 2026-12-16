"""Smoke-test client:  python scripts/sample_client.py enroll E1 a.jpg b.jpg c.jpg
                      python scripts/sample_client.py verify E1 selfie.jpg"""
import os
import sys

import httpx

BASE = os.getenv("FACE_URL", "http://localhost:8000")
HEAD = {"X-API-Key": os.getenv("FACE_API_KEY", "change-me-long-random-key")}


def main():
    cmd, emp, *paths = sys.argv[1:]
    with httpx.Client(base_url=BASE, headers=HEAD, timeout=30) as c:
        if cmd == "enroll":
            files = [("images", (p, open(p, "rb"), "image/jpeg")) for p in paths]
            r = c.post("/v1/faces/enroll", data={"employee_id": emp}, files=files)
        elif cmd == "verify":
            r = c.post("/v1/faces/verify", data={"employee_id": emp},
                       files={"image": (paths[0], open(paths[0], "rb"), "image/jpeg")})
        elif cmd == "delete":
            r = c.delete(f"/v1/faces/{emp}")
        else:
            sys.exit("cmd = enroll | verify | delete")
    print(r.status_code, r.text)


if __name__ == "__main__":
    main()
