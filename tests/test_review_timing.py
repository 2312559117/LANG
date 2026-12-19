import pytest

from lockframe.drift_review import DriftReview, REVIEW_REVISION, TIMED_REVIEW_REVISION


def observe(review, i, score=.54, **kwargs):
    return review.observe(i, score, "tracked", [.4, .5], [.3, .4, .2, .2], **kwargs)


@pytest.mark.parametrize("fps,expected", [(24, 5), (30, 6), (59.94, 12), (120, 24)])
def test_time_based_threshold_and_warning(fps, expected):
    review = DriftReview("standard", fps)
    for frame in range(1, expected):
        assert observe(review, frame) is None
        assert (review.warning is not None) == (frame >= (expected+1)//2)
    event = observe(review, expected)
    assert event["start"] == 1 and event["end"] == expected and not event["confirmed_lost"]
    assert observe(review, expected+1) is None
    assert observe(review, expected+2, .94) is None and review.warning is None


def test_timing_snapshot_rejects_cross_mode_and_recovers_reverse():
    review = DriftReview("standard", 60)
    for i in range(38, 28, -1):
        observe(review, i, .96)
    for i in range(28, 20, -1):
        observe(review, i, .87, identity_conflict=True)
    state = review.snapshot()
    assert state["revision"] == TIMED_REVIEW_REVISION and state["baseline"] == pytest.approx(.96)
    opts = dict(start=0, end=40, frame=21, direction=-1)
    assert not DriftReview("standard", 30).restore(state, **opts)
    assert not DriftReview("standard", 60).restore(dict(state, identity_conflict=1), **opts)
    assert not DriftReview("standard").restore(state, **opts)
    new = DriftReview("standard", 60)
    assert new.restore(state, **opts)
    for i in range(20, 16, -1):
        event = observe(new, i, .87, identity_conflict=True)
    assert event["frame"] == 17 and "外观" in event["reason"]
    assert new.baseline == pytest.approx(.96)


def test_coherent_motion_only_explains_relative_drop():
    review = DriftReview("standard", 60)
    for i in range(15):
        observe(review, i, .98)
    for i in range(15, 38):
        assert not observe(review, i, .73, coherent_motion=True)
        assert review.warning is None and review.baseline == pytest.approx(.98)
    for i in range(38, 50):
        event = observe(review, i, .51, coherent_motion=True)
    assert event and event["frame"] == 49
    assert review.observe(50, 0., 'lost', [.5, .5], [.4, .4, .2, .2]) is None
    assert not review.warning and not review.streak


def test_identity_does_not_accumulate_with_unrelated_weak_evidence():
    review = DriftReview("standard", 30)
    for i in range(5):
        assert not observe(review, i)
    assert not observe(review, 5, .96, identity_conflict=True)
    assert not review.warning and not review.stable
    assert not observe(review, 6, .98)
    assert not review.streak
    assert DriftReview("standard").snapshot()["revision"] == REVIEW_REVISION
    for fps in (0, -3., float("nan")):
        with pytest.raises(ValueError):
            DriftReview("standard", fps)
