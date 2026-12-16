.PHONY: setup up down logs test eval
setup:   ; cp -n .env.example .env || true
up:      ; docker compose up --build -d
down:    ; docker compose down
logs:    ; docker compose logs -f face-service
test:    ; pytest -q -m "not integration"
eval:    ; python scripts/evaluate_thresholds.py --dataset dataset --target-far 0.001
