from dataclasses import replace
from queue import SimpleQueue
import threading

import cv2
import numpy as np
import pytest

from lockframe import checkpoints, sequence
from lockframe.batch_export import validate_clip
from lockframe.export import export_video
from lockframe.models import Settings, VideoInfo, file_fingerprint
from lockframe.tracking import FeatureTracker, track_video
from lockframe.tracking_pause import TrackingPaused, computed_mask


def pattern(side=52, seed=42):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 256, (side, side), np.uint8), (3, 3), .55)


def scene(x=130, width=52, *, texture=None, background=None):
    image = np.full((200, 360), 25, np.uint8) if background is None else background.copy()
    half = width // 2
    if texture is None:
        texture = pattern()
    image[100-half:100+half, x-half:x+half] = cv2.resize(texture, (width, width))
    return image


def center(obs):
    return obs.box[:2] + obs.box[2:] / 2


@pytest.mark.parametrize("contrast", [1., .28])
def test_wide_selection_follows_small_center_over_textured_background(contrast):
    bg = pattern(360, seed=56)[:200]
    tile = (115 + (pattern().astype(float)-115)*contrast).astype(np.uint8)
    first = scene(texture=tile, background=bg)
    tracker = FeatureTracker(first, [72, 42, 116, 116], tracking_guard=True)
    original = tracker._motion_reference.copy()
    for x in range(131, 171):
        observation = tracker.step(scene(x, texture=tile, background=bg))
        assert observation.state != 'lost'
        assert np.linalg.norm(center(observation)-[x,100]) < 2
    np.testing.assert_array_equal(tracker._motion_reference, original)
    assert not np.shares_memory(tracker.guard.history, tracker._motion_adaptive)


def test_zoom_updates_box_only_with_measurements():
    tile = pattern(80)
    first = scene(width=80, texture=tile)
    tracker = FeatureTracker(first, [90, 60, 80, 80], tracking_guard=True)
    for i in range(1, 41):
        obs = tracker.step(scene(130+i, width=80+2*round(i/2), texture=tile))
        assert obs.state != 'lost'
    np.testing.assert_allclose(obs.box[2:], 120, atol=3)
    np.testing.assert_allclose(center(obs), [170, 100], atol=1)


def test_occlusion_needs_unique_identity_and_freezes_history():
    tracker = FeatureTracker(scene(), [104, 74, 52, 52], tracking_guard=True)
    for x in range(131, 142):
        tracker.step(scene(x))
    assert tracker.adaptation_updates > 0
    trusted = tracker._motion_adaptive.copy()
    older = tracker.guard.history.copy()
    for image in (np.full_like(scene(), 25), scene(142, texture=pattern(seed=611))):
        missing = tracker.step(image)
        assert missing.state == 'lost' and missing.confidence == 0.
    duplicate = scene(173, background=scene(117))
    assert tracker.step(duplicate).state == 'lost'
    recovered = tracker.step(scene(148))
    assert recovered.state == 'recovered' and tracker.guard.cooldown > 0
    np.testing.assert_allclose(center(recovered), [148, 100], atol=1)
    np.testing.assert_array_equal(tracker._motion_adaptive, trusted)
    np.testing.assert_array_equal(tracker.guard.history, older)


def test_static_border_does_not_validate_new_center():
    background = pattern(360, seed=10)[:200]
    tracker = FeatureTracker(scene(background=background), [72, 42, 116, 116], tracking_guard=True)
    replaced = scene(background=background, texture=pattern(seed=900))
    assert tracker.step(replaced).state == 'lost'
    assert not tracker.adaptation_updates


@pytest.fixture
def video(tmp_path, monkeypatch):
    from lockframe import performance
    source = tmp_path / "试验.bin"
    source.write_bytes(b"guard fixture")
    mono = [scene(130+i) for i in range(31)]
    info = VideoInfo(str(source), 360, 200, 60., len(mono)/60, frames=len(mono),
                     proxy=str(source), fingerprint=file_fingerprint(str(source)))

    class Cache:
        peak_bytes = hits = 0
        def __init__(self, path, options, cancel):
            pass
        def read(self, i):
            return mono[i]
        def iter_frames(self, indices):
            for i in indices:
                yield i, self.read(i)
        def close(self):
            pass

    monkeypatch.setattr(performance, 'GrayFrameCache', Cache)
    monkeypatch.setenv('LOCKFRAME_CACHE_DIR', str(tmp_path / 'cache'))
    return info, {0:(104/360, 74/200, 52/360, 52/200)}, mono


def test_snapshot_disk_and_memory_continuations_agree(video, tmp_path):
    info, anchors, _ = video
    args = (info, anchors, 0, 30, threading.Event())
    kwargs = dict(tracking_guard=True, drift_review="standard")
    reference = track_video(*args, **kwargs)
    pause = threading.Event()
    def progress(event):
        if event['frame'] == 14:
            pause.set()
    with pytest.raises(TrackingPaused) as raised:
        track_video(*args, **kwargs, segmented_tracking=True, segment_frames=10,
                    pause_event=pause, on_frame=progress)
    stopped = raised.value
    assert computed_mask(stopped.result).sum() == 15
    assert stopped.resume['tracker']['guard_stable'] > 0
    memory = track_video(*args, **kwargs, resume=stopped.resume, previous=stopped.result)
    disk = track_video(*args, **kwargs, segmented_tracking=True, segment_frames=10)
    assert disk.performance['resumed_frames'] == 15
    for actual in (memory, disk):
        np.testing.assert_array_equal(reference.boxes, actual.boxes)
        np.testing.assert_array_equal(reference.confidence, actual.confidence)
        assert reference.states == actual.states and actual.performance['review_state_restores'] == 1
    legacy = track_video(*args, previous=disk, segmented_tracking=True, segment_frames=10,
                         drift_review="standard")
    assert not legacy.performance['tracking_guard']
    assert not legacy.performance['reused_frames'] and not legacy.performance['resumed_frames']
    assert len(list(tmp_path.rglob('*.npz'))) == 2


def test_missing_target_stops_and_corrupt_snapshot_does_not_resume(video, tmp_path):
    info, anchors, frames = video
    frames[13] = np.zeros_like(frames[13])
    args = (info, anchors, 0, 30, threading.Event())
    opts = dict(segmented_tracking=True, tracking_guard=True, segment_frames=10, pause_on_lost=True)
    for _ in range(2):
        with pytest.raises(TrackingPaused) as raised:
            track_video(*args, **opts)
        assert raised.value.frame == 13 and raised.value.reason == 'lost'
        assert not computed_mask(raised.value.result)[14:].any()
    import json
    path = next(tmp_path.rglob("*.npz"))
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        arrays = {k:data[k] for k in data.files if k != "metadata"}
    key = meta["key"]
    assert checkpoints.load_checkpoint(path, key, 31) is not None
    arrays["guard_history"] = arrays["guard_history"][:, :-1]
    np.savez_compressed(path, metadata=np.asarray(json.dumps(meta)), **arrays)
    assert checkpoints.load_checkpoint(path, key, 31) is None
    frames[13] = scene(143)
    assert not track_video(*args, **opts).performance["resumed_frames"]


def test_queue_project_roundtrip_and_export_isolation(video, tmp_path, monkeypatch):
    info, anchors, _ = video
    assert not Settings.from_dict({}).tracking_guard
    with pytest.raises(ValueError):
        Settings(tracking_guard=1).validate()
    monkeypatch.setattr(sequence, "_cancel", threading.Event())
    monkeypatch.setattr(sequence, "_events", SimpleQueue())
    clip = sequence.Clip(info, Settings(tracking_guard=True), anchors, 0, 30)
    clip.track = sequence._track_clip(clip, 1)
    assert clip.track.performance['tracking_guard'] and clip.result_current
    path = tmp_path / 'test.locksequence'
    sequence.save_sequence(path, [clip])
    restored, = sequence.read_sequence(path)
    assert restored.settings.tracking_guard and restored.result_current
    validate_clip(restored)
    restored.settings = replace(clip.settings, tracking_guard=False)
    assert not restored.result_current
    with pytest.raises(ValueError, match="重新跟踪"):
        validate_clip(restored)
    with pytest.raises(ValueError, match="增强防漂移"):
        export_video(info, restored.track, restored.settings, str(tmp_path/'out.mp4'), threading.Event())


def test_advanced_geometry_does_not_use_ordinary_solver():
    for options in (dict(perspective=True), dict(adaptive_reference=True), dict(planar_region=True)):
        tracker = FeatureTracker(scene(), [104, 74, 52, 52], tracking_guard=True, **options)
        assert tracker.guard is None and not tracker._mstrack_v2
