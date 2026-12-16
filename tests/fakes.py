import numpy as np

from app.domain.errors import FaceError
from app.domain.models import Candidate, FaceData


def unit(vec):
    v = np.asarray(vec, dtype=np.float32)
    return v / np.linalg.norm(v)


def vec_with_similarity(base, sim, seed=0):
    """Return a unit vector whose cosine similarity to `base` is `sim`."""
    rng = np.random.default_rng(seed)
    r = rng.normal(size=base.shape).astype(np.float32)
    r -= base * np.dot(r, base)
    r = r / np.linalg.norm(r)
    return unit(base * sim + r * np.sqrt(1 - sim ** 2))


class FakeEngine:
    model_version = "fake-1"

    def __init__(self, embedding=None, error=None, quality=0.95):
        self.embedding, self.error, self.quality = embedding, error, quality
        self.queue = None

    def extract(self, image):
        if self.error:
            raise FaceError(self.error, "fake error")
        emb = self.queue.pop(0) if self.queue else self.embedding
        return FaceData(emb, (0, 0, 100, 100), self.quality, self.model_version)


class FakeLiveness:
    name = "fake"

    def __init__(self, value=0.99):
        self.value = value

    def score(self, image, bbox):
        return self.value


class FakeRepo:
    def __init__(self):
        self.data = {}

    def replace_employee(self, employee_id, templates):
        self.data[employee_id] = [np.asarray(t[0]) for t in templates]

    def get_embeddings(self, employee_id):
        return list(self.data.get(employee_id, []))

    def nearest_employees(self, embedding, k, exclude_employee=None):
        out = []
        for emp, embs in self.data.items():
            if emp == exclude_employee:
                continue
            out.append(Candidate(emp, float(max(np.dot(embedding, e) for e in embs))))
        return sorted(out, key=lambda c: -c.similarity)[:k]

    def info(self, employee_id):
        embs = self.data.get(employee_id)
        if not embs:
            return None
        return {"employee_id": employee_id, "template_count": len(embs),
                "model_version": "fake-1", "enrolled_at": "2026-01-01T00:00:00Z",
                "average_quality": 0.9}

    def delete_employee(self, employee_id):
        return len(self.data.pop(employee_id, []))

    def ping(self):
        return True


class FakeLog:
    def __init__(self):
        self.events = []

    def record(self, *args):
        self.events.append(args)

    def purge_older_than(self, days):
        return 0
