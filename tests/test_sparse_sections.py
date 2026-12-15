import threading

import numpy as np
import pytest

from lockframe.models import Settings
from lockframe.section_workflow import tracking_ranges
from lockframe.stabilization import build_plan
from lockframe.tracking import track_video
from lockframe.tracking_pause import computed_mask, is_complete, TrackingPaused
from test_tracking_sections import section_scene, record_steps


def test_sparse_sections_only_measure_selected_frames(section_scene, monkeypatch):
    info, box = section_scene
    sections = [{'start': 2, 'end': 7}, {'start': 15, 'end': 20}]
    anchors = {4: box(4), 17: box(17)}
    assert tracking_ranges(True, sections, anchors, 0, 23) == sections
    calls = record_steps(monkeypatch)
    events = []
    result = track_video(info, anchors, 0, 23, threading.Event(),
                         tracking_sections=sections, on_frame=events.append)
    expected = np.zeros(24, dtype=bool)
    expected[2:8] = True
    expected[15:21] = True
    assert is_complete(result) and not result.lost_frames
    np.testing.assert_array_equal(computed_mask(result), expected)
    assert all(expected[frame] for frame in calls)
    assert len(calls) == 10 and len(events) == 12
    assert events[-1]['completed'] == events[-1]['total'] == 12
    result.validate(info.frames)

    plan = build_plan(info, result, Settings(resolution=0, acceleration='cpu'))
    for matrix in plan.matrices[~expected]:
        np.testing.assert_allclose(matrix, [[1., 0., 0.], [0., 1., 0.]])
    square = build_plan(info, result, Settings(resolution=0, acceleration='cpu', aspect='1:1', target_x=.8))
    assert (square.width, square.height) == (160, 160)
    np.testing.assert_allclose(square.matrices[10], [[1., 0., -40.], [0., 1., 0.]])


def test_sparse_checkpoint_resumes_selected_frames(section_scene, monkeypatch):
    info, box = section_scene
    sections = [{'start': 2, 'end': 7}, {'start': 15, 'end': 20}]
    anchors = {4: box(4), 17: box(17)}
    calls = record_steps(monkeypatch)
    kwargs = dict(tracking_sections=sections, segmented_tracking=True, segment_frames=10)
    first = track_video(info, anchors, 0, 23, threading.Event(), **kwargs)
    calls.clear()
    second = track_video(info, anchors, 0, 23, threading.Event(), **kwargs)
    assert not calls and second.performance['resumed_frames'] == 12
    np.testing.assert_array_equal(computed_mask(first), computed_mask(second))


def test_sparse_pause_and_continue_preserves_untracked_gaps(section_scene, monkeypatch):
    info, box = section_scene
    sections = [{'start': 2, 'end': 7}, {'start': 15, 'end': 20}]
    anchors = {4: box(4), 17: box(17)}
    calls = record_steps(monkeypatch)
    pause = threading.Event()
    def observe(event):
        if event['frame'] == 18:
            pause.set()
    kwargs = dict(tracking_sections=sections, segmented_tracking=True, segment_frames=10)
    with pytest.raises(TrackingPaused) as raised:
        track_video(info, anchors, 0, 23, threading.Event(), pause_event=pause, on_frame=observe, **kwargs)
    paused = raised.value
    assert paused.frame == 18 and not computed_mask(paused.result)[8:15].any()
    calls.clear()
    final = track_video(info, anchors, 0, 23, threading.Event(), previous=paused.result, resume=paused.resume, **kwargs)
    assert is_complete(final) and not final.lost_frames and not computed_mask(final)[8:15].any()
    assert calls == [19, 20]


def test_sparse_clip_identity_ignores_anchors_outside_sections(section_scene):
    from lockframe.regions import anchors_match
    info, box = section_scene
    sections = [{'start': 2, 'end': 7}, {'start': 15, 'end': 20}]
    anchors = {0: box(0), 4: box(4), 17: box(17)}
    result = track_video(info, anchors, 0, 23, threading.Event(), tracking_sections=sections)
    assert anchors_match(result, anchors, 0, 23)


def test_sparse_true_lost_still_pauses_until_corrected(section_scene, monkeypatch):
    info, box = section_scene
    sections = [{'start': 2, 'end': 7}, {'start': 15, 'end': 20}]
    anchors = {4: box(4), 17: box(17)}
    calls = record_steps(monkeypatch, lost_frame=18)
    kwargs = dict(tracking_sections=sections, pause_on_lost=True)
    with pytest.raises(TrackingPaused) as raised:
        track_video(info, anchors, 0, 23, threading.Event(), **kwargs)
    paused = raised.value
    assert paused.reason == 'lost' and paused.frame == 18
    assert paused.result.lost_frames == [18] and not computed_mask(paused.result)[8:15].any()
    calls.clear()
    with pytest.raises(TrackingPaused):
        track_video(info, anchors, 0, 23, threading.Event(), previous=paused.result, resume=paused.resume, **kwargs)
    assert not calls
    anchors[18] = box(18)
    result = track_video(info, anchors, 0, 23, threading.Event(), previous=paused.result, resume=paused.resume, **kwargs)
    assert is_complete(result) and not result.lost_frames
    assert calls == [19, 20] and not computed_mask(result)[8:15].any()


def test_invalid_sparse_bitmap_cannot_be_presented_as_complete(section_scene):
    info, box = section_scene
    result = track_video(info, {4: box(4)}, 0, 23, threading.Event(),
                         tracking_sections=[{'start': 2, 'end': 7}])
    result.performance['computed_frames'][3] = False
    with pytest.raises(ValueError, match='位图'):
        result.validate(info.frames)
    result.performance.pop('computed_frames')
    with pytest.raises(ValueError, match='位图'):
        result.validate(info.frames)
