from copy import deepcopy
import json
import subprocess
import threading

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from lockframe.batch_export import prepare_exports, run_exports
from lockframe.demo import demo_frame
from lockframe.export import export_video
from lockframe.media import find_tool, NO_WINDOW
from lockframe.models import Settings
from lockframe.sequence import Clip, read_sequence, save_sequence
from lockframe.tracking import track_video
from lockframe.tracking_pause import computed_mask
from lockframe.v072_check import activate
from test_workflow_v9 import source, window


def sparse_clip(source):
    info = source.info
    sections = [{'start': 2, 'end': 9}, {'start': 20, 'end': 29}]
    anchors = {2: demo_frame(2, info.width, info.height)[1],
               20: demo_frame(20, info.width, info.height)[1]}
    track = track_video(info, anchors, 0, 35, threading.Event(), tracking_sections=sections)
    settings = Settings(acceleration='cpu', resolution=0, target_x=.3, target_y=.6)
    return Clip(info, settings, anchors, 0, 35, track, section_tracking=True, tracking_sections=sections)


def frame(path, index):
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = cap.read()
        assert ok
        return image
    finally:
        cap.release()


def test_preview_gap_and_project_round_trip(window, source, tmp_path):
    clip = sparse_clip(source)
    assert not clip.track.lost_frames
    activate(window, [clip])
    window._seek(15)
    QApplication.processEvents()
    assert '未分段' in window.preview_note.text()
    assert window.canvas.source is not None and window.canvas.processed is not None
    assert window.export_button.isEnabled()
    path = tmp_path / '稀疏分段.locksequence'
    save_sequence(path, [clip])
    loaded = read_sequence(path)[0]
    np.testing.assert_array_equal(computed_mask(loaded.track), computed_mask(clip.track))
    assert loaded.result_current and not loaded.track.lost_frames


def test_single_and_batch_export_preserve_gap_and_duration(source, tmp_path):
    clip = sparse_clip(source)
    assert not clip.track.lost_frames
    target = tmp_path / '单条输出.mp4'
    product = export_video(clip.info, clip.track, clip.settings, str(target), threading.Event())
    assert product['frames'] == 36 and abs(product['duration'] - 36 / clip.info.fps) < 1e-6
    raw = subprocess.check_output([find_tool('ffprobe'), '-v', 'error', '-count_frames', '-show_streams',
                                   '-of', 'json', str(target)], creationflags=NO_WINDOW)
    streams = json.loads(raw)['streams']
    video = next(item for item in streams if item['codec_type'] == 'video')
    assert int(video['nb_read_frames']) == 36
    assert any(item['codec_type'] == 'audio' for item in streams) == clip.info.has_audio
    original, exported = frame(clip.info.path, 15), frame(target, 15)
    assert original.shape == exported.shape
    assert np.abs(original.astype(float)-exported.astype(float)).mean() < 10
    tasks = prepare_exports([deepcopy(clip)], tmp_path)
    assert len(tasks) == 1 and not tasks[0].reason
    result = run_exports(tasks, threading.Event())
    assert result[0]['state'] == '完成'


def test_retime_does_not_interpolate_across_skipped_boundaries(source, tmp_path):
    from lockframe.time_remap_model import make_constant_speed
    clip = sparse_clip(source)
    clip.settings.retime = make_constant_speed(speed=.5)
    clip.settings.retime.update(optical_flow=True, flow_backend='dis', allow_frame_fallback=False)
    target = tmp_path / '跨边界.mp4'
    with pytest.raises(ValueError, match='分段边界'):
        export_video(clip.info, clip.track, clip.settings, str(target), threading.Event())
    assert not target.exists()
    clip.settings.retime['allow_frame_fallback'] = True
    report = export_video(clip.info, clip.track, clip.settings, str(target), threading.Event())
    assert report['frames'] == 72 and target.is_file()
