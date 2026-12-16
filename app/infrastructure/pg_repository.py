from typing import List, Optional, Sequence, Tuple

import numpy as np

from app.domain.models import Candidate


class PgTemplateRepository:
    def __init__(self, pool):
        self.pool = pool

    def replace_employee(self, employee_id: str,
                         templates: Sequence[Tuple[np.ndarray, float, str]]) -> None:
        with self.pool.connection() as conn:       # one transaction: delete + insert
            conn.execute("DELETE FROM face_templates WHERE employee_id = %s", (employee_id,))
            for emb, quality, model in templates:
                conn.execute(
                    "INSERT INTO face_templates (employee_id, embedding, quality, model_version) "
                    "VALUES (%s, %s, %s, %s)",
                    (employee_id, np.asarray(emb, dtype=np.float32), float(quality), model))

    def get_embeddings(self, employee_id: str) -> List[np.ndarray]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT embedding FROM face_templates WHERE employee_id = %s", (employee_id,)
            ).fetchall()
        return [np.asarray(r[0], dtype=np.float32) for r in rows]

    def nearest_employees(self, embedding: np.ndarray, k: int,
                          exclude_employee: Optional[str] = None) -> List[Candidate]:
        vec = np.asarray(embedding, dtype=np.float32)
        raw_limit = max(k * 5, 10)    # several templates per person -> over-fetch, then group
        where = "WHERE employee_id <> %(ex)s" if exclude_employee else ""
        sql = f"""
            SELECT employee_id, MAX(sim) AS sim FROM (
                SELECT employee_id, 1 - (embedding <=> %(v)s) AS sim
                FROM face_templates {where}
                ORDER BY embedding <=> %(v)s
                LIMIT %(lim)s
            ) t GROUP BY employee_id ORDER BY sim DESC LIMIT %(k)s
        """
        params = {"v": vec, "lim": raw_limit, "k": k, "ex": exclude_employee}
        with self.pool.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [Candidate(r[0], float(r[1])) for r in rows]

    def info(self, employee_id: str) -> Optional[dict]:
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT count(*), max(model_version), max(created_at), avg(quality) "
                "FROM face_templates WHERE employee_id = %s", (employee_id,)).fetchone()
        if not row or row[0] == 0:
            return None
        return {"employee_id": employee_id, "template_count": row[0],
                "model_version": row[1], "enrolled_at": row[2],
                "average_quality": float(row[3]) if row[3] is not None else None}

    def delete_employee(self, employee_id: str) -> int:
        with self.pool.connection() as conn:
            cur = conn.execute("DELETE FROM face_templates WHERE employee_id = %s", (employee_id,))
            return cur.rowcount

    def ping(self) -> bool:
        try:
            with self.pool.connection() as conn:
                conn.execute("SELECT 1")
            return True
        except Exception:
            return False


class PgEventLog:
    def __init__(self, pool):
        self.pool = pool

    def record(self, request_id, employee_id, endpoint, decision, similarity, liveness, reason):
        with self.pool.connection() as conn:
            conn.execute(
                "INSERT INTO verification_log "
                "(request_id, employee_id, endpoint, decision, similarity, liveness, reason) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s)",
                (request_id, employee_id, endpoint, decision, similarity, liveness, reason))

    def purge_older_than(self, days: int) -> int:
        with self.pool.connection() as conn:
            cur = conn.execute(
                "DELETE FROM verification_log WHERE created_at < now() - make_interval(days => %s)",
                (days,))
            return cur.rowcount
