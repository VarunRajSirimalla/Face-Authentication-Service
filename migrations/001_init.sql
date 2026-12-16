CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS face_templates (
  id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  employee_id   TEXT NOT NULL,
  embedding     VECTOR(512) NOT NULL,
  quality       REAL,
  model_version TEXT NOT NULL,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_face_templates_employee ON face_templates (employee_id);
CREATE INDEX IF NOT EXISTS ix_face_templates_embedding
  ON face_templates USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS verification_log (
  id          BIGSERIAL PRIMARY KEY,
  request_id  TEXT,
  employee_id TEXT,
  endpoint    TEXT NOT NULL,
  decision    TEXT NOT NULL,
  similarity  REAL,
  liveness    REAL,
  reason      TEXT,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_verification_log_created ON verification_log (created_at);
CREATE INDEX IF NOT EXISTS ix_verification_log_employee ON verification_log (employee_id, created_at DESC);
