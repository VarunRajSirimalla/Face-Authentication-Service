from app.domain.models import Candidate, Decision
from app.domain.policies import Thresholds, decide_identify, decide_verify

T = Thresholds(match=0.55, review=0.45, liveness=0.7, margin=0.05)


def test_verify_match():
    assert decide_verify(0.60, 0.9, T) == (Decision.MATCH, None)


def test_verify_boundary_is_inclusive():
    assert decide_verify(0.55, 0.9, T)[0] == Decision.MATCH
    assert decide_verify(0.45, 0.9, T)[0] == Decision.REVIEW


def test_verify_review_and_no_match():
    assert decide_verify(0.50, 0.9, T) == (Decision.REVIEW, "LOW_CONFIDENCE")
    assert decide_verify(0.30, 0.9, T) == (Decision.NO_MATCH, "FACE_MISMATCH")


def test_verify_liveness_overrides_high_similarity():
    assert decide_verify(0.95, 0.2, T) == (Decision.NO_MATCH, "LIVENESS_FAILED")


def test_identify_clear_match():
    c = [Candidate("E1", 0.70), Candidate("E2", 0.30)]
    d, emp, best, runner, reason = decide_identify(c, 0.9, T)
    assert (d, emp, reason) == (Decision.MATCH, "E1", None)
    assert runner == 0.30


def test_identify_ambiguous_goes_to_review():
    c = [Candidate("E1", 0.60), Candidate("E2", 0.58)]
    d, emp, _, _, reason = decide_identify(c, 0.9, T)
    assert (d, reason) == (Decision.REVIEW, "AMBIGUOUS")


def test_identify_no_candidates_and_liveness():
    assert decide_identify([], 0.9, T)[0] == Decision.NO_MATCH
    assert decide_identify([Candidate("E1", 0.9)], 0.1, T)[4] == "LIVENESS_FAILED"


def test_identify_low_similarity():
    d, emp, *_ = decide_identify([Candidate("E1", 0.2)], 0.9, T)
    assert d == Decision.NO_MATCH and emp is None
