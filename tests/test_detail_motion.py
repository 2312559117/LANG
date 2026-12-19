"""Feature-level and pipeline regressions for the automatic reflective detail tracker."""
import threading
from dataclasses import asdict

import cv2
import numpy as np
import pytest

from lockframe import performance
from lockframe.models import Settings, VideoInfo, file_fingerprint
from lockframe.tracking import FeatureTracker, track_video
from lockframe.tracking_pause import TrackingPaused, computed_mask


def moving_ring(i, visible=True, x0=100):
    # The scene moves 4 px left while an open, reflective contour travels right.
    y, x = np.indices((180, 320))
    field = 105 + 49*np.cos((x+4*i)*.115) + 28*np.sin((y+x+2*i)*.06)
    gray = np.uint8(field + 20*np.cos(i*.14))
    if visible:
        draw_ring(gray, x0+i)
    return gray


def draw_ring(gray, x):
    for weight, color in [(5, 44), (2, 230)]:
        cv2.circle(gray, (x,90), 31, color, weight, cv2.LINE_AA)
        for point in [(x+6,61), (x-28,103), (x+24,108)]:
            cv2.line(gray, (x,90), point, color, weight, cv2.LINE_AA)


@pytest.mark.parametrize("shape,size", [("rectangle",82), ("ellipse",68), ("rectangle",32)])
def test_parallax_and_reflections_follow_junction(shape, size):
    t = FeatureTracker(moving_ring(0), [100-size/2,90-size/2,size,size], shape, tracking_guard=True)
    assert t._detail_motion
    initial = t._motion_reference.copy()
    for i in range(1,61):
        obs = t.step(moving_ring(i))
        assert obs.state == "tracked"
        np.testing.assert_allclose(obs.box[:2]+size/2, [100+i,90], atol=1.5)
    np.testing.assert_array_equal(t._motion_reference, initial)
    assert t.adaptation_updates > 0


def test_no_learning_from_occlusion_or_ambiguous_return():
    tracker = FeatureTracker(moving_ring(0), [84,74,32,32], tracking_guard=True)
    for i in range(1,10):
        tracker.step(moving_ring(i))
    trusted = tracker._motion_adaptive.copy()
    history = tracker.guard.history.copy()
    assert tracker.step(moving_ring(10, False)).state == 'lost'
    ambiguous = np.full((180,320), 110, np.uint8)
    draw_ring(ambiguous, 70)
    draw_ring(ambiguous, 150)
    assert tracker.step(ambiguous).state == "lost"
    np.testing.assert_array_equal(tracker._motion_adaptive, trusted)
    np.testing.assert_array_equal(tracker.guard.history, history)
    found = tracker.step(moving_ring(12))
    assert found.state == "recovered"
    np.testing.assert_allclose(found.box[:2]+16, [112,90], atol=1)


def test_settings_round_trip_and_incompatible_geometry():
    settings = Settings(tracking_mode="normal", tracking_guard=True)
    restored = Settings.from_dict(asdict(settings))
    restored.validate()
    assert restored == settings
    assert Settings.from_dict({}).tracking_mode == 'normal'
    assert Settings.from_dict({"tracking_mode":"detail","tracking_guard":True}) == settings
    with pytest.raises(ValueError, match="未知的跟踪算法"):
        Settings(tracking_mode="detail").validate()
    for flag in ("perspective", "planar_region", "adaptive_reference"):
        tracker = FeatureTracker(moving_ring(0), [61,51,78,78], tracking_guard=True, **{flag:True})
        assert not tracker._detail_motion


@pytest.fixture
def source(tmp_path, monkeypatch):
    path = tmp_path / "立标.bin"
    path.write_bytes(b"generated scene")
    frames = [moving_ring(i) for i in range(41)]
    info = VideoInfo(str(path),320,180,30.,len(frames)/30,frames=len(frames),
                     proxy=str(path),fingerprint=file_fingerprint(str(path)))

    class Cache:
        peak_bytes = hits = 0

        def __init__(self, path, options, cancel):
            pass

        def read(self, index):
            return frames[index]

        def iter_frames(self, indices):
            for i in indices:
                yield i, self.read(i)

        def close(self):
            pass

    monkeypatch.setattr(performance, "GrayFrameCache", Cache)
    monkeypatch.setenv("LOCKFRAME_CACHE_DIR", str(tmp_path/"cache"))
    return (info, {0:(61/320,51/180,78/320,78/180)}, 0,40,threading.Event()), frames


def test_detail_resume_with_isolated_revision_and_state(source):
    args, _ = source
    options = dict(mode="normal", tracking_guard=True, drift_review="standard")
    clean = track_video(*args, **options)
    clean.validate(args[0].frames)
    assert not clean.lost_frames and clean.performance["detail_walks"] == 1
    pause = threading.Event()
    with pytest.raises(TrackingPaused) as exc:
        track_video(*args, **options, segmented_tracking=True, segment_frames=10,
                    pause_event=pause, on_frame=lambda e: pause.set() if e["frame"]==14 else None)
    partial = exc.value
    assert computed_mask(partial.result).sum() == 15
    disk = track_video(*args, **options, segmented_tracking=True, segment_frames=10)
    memory = track_video(*args, **options, previous=partial.result, resume=partial.resume)
    assert disk.performance["resumed_frames"] == 15
    for actual in (disk, memory):
        np.testing.assert_array_equal(clean.positions, actual.positions)
        np.testing.assert_array_equal(clean.confidence, actual.confidence)
        assert actual.states == clean.states
    ordinary = track_video(*args, previous=clean, tracking_guard=False, drift_review='standard',
                           segmented_tracking=True, segment_frames=10)
    assert not ordinary.performance["reused_frames"] and not ordinary.performance["resumed_frames"]
    assert ordinary.tracking_mode == "normal"


def test_missing_detail_pauses_and_cannot_resume_without_correction(source):
    args, frames = source
    frames[18] = moving_ring(18,False)
    options = dict(mode="normal", pause_on_lost=True, tracking_guard=True,
                   segmented_tracking=True, segment_frames=10)
    for _ in range(2):
        with pytest.raises(TrackingPaused) as exc:
            track_video(*args, **options)
        assert exc.value.frame == 18 and exc.value.reason == "lost"
        assert not computed_mask(exc.value.result)[19:].any()


def test_ordinary_selects_per_seed_and_preserves_dense_and_legacy_paths(source):
    args, frames = source
    data = np.random.default_rng(8).integers(0,256,(78,78),dtype=np.uint8)
    for i in range(21,41):
        frames[i] = np.full((180,320),30,np.uint8)
        frames[i][51:129,61+i:139+i] = data
    args[1][21] = (82/320,51/180,78/320,78/180)
    mixed = track_video(*args, tracking_guard=True)
    assert mixed.tracking_mode == "normal" and mixed.performance["detail_walks"] == 1
    assert mixed.states[21] == "manual" and not mixed.lost_frames
    np.testing.assert_allclose(mixed.positions[:,0]*320, 100+np.arange(41), atol=1.)
    legacy = FeatureTracker(frames[0], [61,51,78,78], tracking_guard=False)
    assert legacy.guard is None and not legacy._detail_motion


def test_old_sequence_migrates_only_matched_result_pairs(source, tmp_path):
    import json
    from lockframe import sequence
    from lockframe.batch_export import validate_clip
    args, _ = source
    track = track_video(*args,tracking_guard=True)
    path = tmp_path/'old.locksequence'
    clip = sequence.Clip(args[0],Settings(tracking_guard=True),args[1],0,40,track=track)
    sequence.save_sequence(path, [clip])
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data["clips"][0]
    raw["settings"]["tracking_mode"] = raw["track"]["tracking_mode"] = "detail"
    raw["track"]["performance"]["tracking_revision"] = "detail-v1"
    path.write_text(json.dumps(data),encoding="utf-8")
    restored, = sequence.read_sequence(path)
    assert restored.settings.tracking_mode == restored.track.tracking_mode == "normal"
    np.testing.assert_array_equal(restored.track.positions, track.positions)
    validate_clip(restored)
    fresh = track_video(*args,tracking_guard=True,previous=restored.track)
    assert not fresh.performance["reused_frames"]
    assert fresh.performance["detail_walks"] == 1
    sequence.save_sequence(path, [restored])
    assert json.loads(path.read_text(encoding="utf-8"))["clips"][0]["track"]["tracking_mode"]=="normal"
    raw["settings"]["tracking_mode"] = "normal"
    path.write_text(json.dumps(data),encoding="utf-8")
    stale, = sequence.read_sequence(path)
    assert stale.track is None and stale.anchors == args[1]


def test_initialization_failure_falls_back_without_hiding_later_losses(monkeypatch):
    from lockframe import detail_motion
    def reject(*args):
        raise ValueError("weak patch")
    monkeypatch.setattr(detail_motion, "DetailMotion", reject)
    t = FeatureTracker(moving_ring(0),[61,51,78,78],tracking_guard=True)
    assert not t._detail_motion and t.guard is not None
    assert t.step(np.full((180,320),127,np.uint8)).state=="lost"


def test_seed_classifier_rejects_repeated_edges_and_dense_noise():
    from lockframe.detail_motion import prefer_detail
    stripes=np.tile(np.uint8(([60]*6+[205]*6)*20), (120,1))
    box=np.array([40,20,78,78],float)
    assert not prefer_detail(stripes,box,"rectangle")
    assert not prefer_detail(np.full_like(stripes,127),box,"rectangle")
    assert not prefer_detail(np.random.default_rng(121).integers(0,256,stripes.shape,dtype=np.uint8),box,"rectangle")
