# Face Recognition Service

Standalone service (FastAPI + InsightFace + PostgreSQL/pgvector) for HRMS attendance.
It answers one question: *"is this the face of employee X (or who is it)?"* —
attendance rules (IN/OUT, late, shifts) stay in the HRMS.

## Quick start
```bash
cp .env.example .env            # set API_KEYS
docker compose up --build -d    # first start downloads ~280 MB of models into ./models
open http://localhost:8000/docs # Swagger UI
python scripts/sample_client.py enroll E1 a.jpg b.jpg c.jpg
python scripts/sample_client.py verify E1 selfie.jpg
```

## Run tests
```bash
pip install -r requirements-dev.txt
pytest -q -m "not integration"    # no GPU / DB / models needed
```

## Architecture
```
api/            HTTP only: routes, schemas, auth, image decoding
application/    use cases (enroll, verify, identify, manage) + ports (interfaces)
domain/         pure rules: thresholds, decisions, errors, models
infrastructure/ adapters: InsightFace, anti-spoof ONNX, Postgres, config
container.py    composition root (only place that picks adapters)
```
Dependencies point inward. Swap the engine (e.g. AWS Rekognition) by writing a new adapter
for `FaceEngine` and changing one line in `container.py`.

## Before you trust it (acceptance checklist)
1. **Enable liveness.** Default is `LIVENESS_PROVIDER=disabled` (dev only). Put a MiniFASNet ONNX
   file in `models/antispoof/`, set `LIVENESS_PROVIDER=onnx`, and verify the preprocessing
   assumptions in `app/infrastructure/antispoof_liveness.py` against your model.
2. **Tune thresholds** with your own photos: put `dataset/<person>/*.jpg` (5+ photos each,
   varied conditions) and run `make eval`. Copy the suggested values into `.env`.
3. **Spoof test**: printed photo, phone screen, video replay. Record the rejection rate.
4. **Load test** `verify` with ~50 concurrent requests; target p95 < 1.5 s.
5. **Production**: remove the `ports:` mapping in compose, put TLS in front, rotate `API_KEYS`,
   keep the service on a private network (HRMS only; Flutter never calls it directly).

## Operations notes
* Each worker loads its own model copy (~1 GB RAM). Scale with replicas.
* Changing `MODEL_NAME` changes embeddings: re-enroll everyone (`model_version` is stored per template).
* `verification_log` rows are purged after `LOG_RETENTION_DAYS` at startup.
* Images are never stored.

## Integration (later)
* `.NET 4.8` HRMS: see `docs/integration/FaceServiceClient.cs`
* API contract: `docs/API.md` and Swagger at `/docs`
* Flutter -> HRMS endpoint -> this service.
