import numpy as np
import pytest

from app.application.enroll import EnrollUseCase
from app.application.identify import IdentifyUseCase
from app.application.manage import ManageUseCase
from app.application.verify import VerifyUseCase
from app.domain.errors import FaceError, NotEnrolled
from app.domain.policies import Thresholds
from tests.fakes import FakeEngine, FakeLiveness, FakeLog, FakeRepo, unit, vec_with_similarity

T = Thresholds()
rng = np.random.default_rng(42)
ALICE = unit(rng.normal(size=512))
BOB = unit(rng.normal(size=512))


def make(engine, liveness=None, repo=None):
    repo = repo or FakeRepo()
    log = FakeLog()
    liveness = liveness or FakeLiveness()
    return repo, log, dict(
        enroll=EnrollUseCase(engine, liveness, repo, log, T, 3, 5, 0.5),
        verify=VerifyUseCase(engine, liveness, repo, log, T),
        identify=IdentifyUseCase(engine, liveness, repo, log, T),
        manage=ManageUseCase(repo, log))


def enroll(uc, engine, emb, emp):
    engine.queue = [vec_with_similarity(emb, 0.9, seed=i) for i in range(3)]
    return uc["enroll"].execute(emp, [object()] * 3)


def test_enroll_then_verify_match():
    eng = FakeEngine()
    repo, log, uc = make(eng)
    assert enroll(uc, eng, ALICE, "A1").templates_stored == 3
    eng.queue = None
    eng.embedding = vec_with_similarity(ALICE, 0.9, seed=99)
    assert uc["verify"].execute("A1", object()).decision == "MATCH"


def test_verify_wrong_person_is_no_match():
    eng = FakeEngine()
    repo, log, uc = make(eng)
    enroll(uc, eng, ALICE, "A1")
    eng.queue, eng.embedding = None, BOB
    assert uc["verify"].execute("A1", object()).decision == "NO_MATCH"


def test_verify_not_enrolled():
    eng = FakeEngine(embedding=ALICE)
    _, _, uc = make(eng)
    with pytest.raises(NotEnrolled):
        uc["verify"].execute("nobody", object())


def test_verify_spoof_rejected():
    eng = FakeEngine()
    repo, log, uc = make(eng, FakeLiveness(0.99))
    enroll(uc, eng, ALICE, "A1")
    uc["verify"].liveness = FakeLiveness(0.1)
    eng.queue, eng.embedding = None, ALICE
    r = uc["verify"].execute("A1", object())
    assert (r.decision, r.reason) == ("NO_MATCH", "LIVENESS_FAILED")


def test_enroll_wrong_image_count():
    eng = FakeEngine(embedding=ALICE)
    _, _, uc = make(eng)
    with pytest.raises(FaceError) as e:
        uc["enroll"].execute("A1", [object()])
    assert e.value.code == "INVALID_IMAGE_COUNT"


def test_enroll_inconsistent_images():
    eng = FakeEngine()
    _, _, uc = make(eng)
    eng.queue = [ALICE, BOB, ALICE]
    with pytest.raises(FaceError) as e:
        uc["enroll"].execute("A1", [object()] * 3)
    assert e.value.code == "INCONSISTENT_IMAGES"


def test_enroll_duplicate_identity_blocked():
    eng = FakeEngine()
    repo, _, uc = make(eng)
    enroll(uc, eng, ALICE, "A1")
    with pytest.raises(FaceError) as e:
        enroll(uc, eng, ALICE, "IMPOSTER")
    assert e.value.code == "DUPLICATE_IDENTITY" and e.value.status == 409


def test_reenroll_same_employee_replaces_templates():
    eng = FakeEngine()
    repo, _, uc = make(eng)
    enroll(uc, eng, ALICE, "A1")
    enroll(uc, eng, ALICE, "A1")
    assert len(repo.data["A1"]) == 3


def test_identify_picks_right_person():
    eng = FakeEngine()
    repo, _, uc = make(eng)
    enroll(uc, eng, ALICE, "A1")
    enroll(uc, eng, BOB, "B1")
    eng.queue, eng.embedding = None, vec_with_similarity(BOB, 0.9, seed=7)
    r = uc["identify"].execute(object())
    assert (r.decision, r.employee_id) == ("MATCH", "B1")


def test_engine_error_propagates():
    eng = FakeEngine(error="NO_FACE")
    repo, _, uc = make(eng)
    repo.replace_employee("A1", [(ALICE, 0.9, "x")])
    with pytest.raises(FaceError) as e:
        uc["verify"].execute("A1", object())
    assert e.value.code == "NO_FACE"


def test_delete_removes_templates():
    eng = FakeEngine()
    repo, _, uc = make(eng)
    enroll(uc, eng, ALICE, "A1")
    assert uc["manage"].delete("A1") == 3
    with pytest.raises(NotEnrolled):
        uc["manage"].status("A1")
