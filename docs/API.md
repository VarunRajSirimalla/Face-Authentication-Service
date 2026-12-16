# Face Service API Contract (v1)

Auth: header `X-API-Key: <key>` on every `/v1` call. Every response carries `X-Request-ID`.

| Method | Path | Body (multipart/form-data) |
|---|---|---|
| POST | `/v1/faces/enroll` | `employee_id`, `images` x3-5 |
| POST | `/v1/faces/verify` | `employee_id`, `image` (1:1, mobile) |
| POST | `/v1/faces/identify` | `image` (1:N, kiosk) |
| GET | `/v1/faces/{employee_id}` | enrollment status |
| DELETE | `/v1/faces/{employee_id}` | consent withdrawal / exit |
| GET | `/health`, `/metrics` | no auth |

## Decisions
`MATCH` accept | `REVIEW` send to HR queue | `NO_MATCH` reject.
`reason`: `LIVENESS_FAILED`, `LOW_CONFIDENCE`, `FACE_MISMATCH`, `AMBIGUOUS`, `NO_CANDIDATES`.

## Errors
```json
{ "request_id": "…", "error": { "code": "NO_FACE", "message": "No face detected" } }
```
| Code | HTTP | Suggested user message |
|---|---|---|
| NO_FACE | 422 | Face not visible |
| MULTIPLE_FACES | 422 | Only one person in frame |
| FACE_TOO_SMALL | 422 | Move closer |
| LOW_QUALITY | 422 | Better light / hold steady |
| LIVENESS_FAILED (enroll) | 422 | Use a live camera |
| INVALID_IMAGE_COUNT | 422 | Send 3-5 photos |
| INCONSISTENT_IMAGES | 422 | Retake photos |
| DUPLICATE_IDENTITY | 409 | Face enrolled under another employee |
| NOT_ENROLLED | 404 | Enroll first |
| EMPTY_FRAME / INVALID_IMAGE | 422 | Retry capture |
| IMAGE_TOO_LARGE | 413 | Reduce image size |
| UNAUTHORIZED | 401 | Bad API key |
| INVALID_REQUEST | 422 | Malformed request |

Note: a failed liveness on `verify`/`identify` is **HTTP 200** with `decision=NO_MATCH`, `reason=LIVENESS_FAILED`.
