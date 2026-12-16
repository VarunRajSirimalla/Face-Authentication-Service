from prometheus_client import Counter, Histogram

DECISIONS = Counter("face_decisions_total", "Decisions by endpoint", ["endpoint", "decision"])
ERRORS = Counter("face_errors_total", "Errors by code", ["code"])
LATENCY = Histogram("face_request_seconds", "Request latency", ["endpoint"])
