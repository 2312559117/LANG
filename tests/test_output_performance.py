"""Bounded raw-video buffers, private export snapshots and late source changes."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event
from types import SimpleNamespace
import pickle
import shutil

import numpy as np
import pytest

from lockframe.batch_export import prepare_exports
from lockframe.export import _read_frames, export_video
from lockframe.media import Cancelled, inspect_video, resource_root
from lockframe.models import Settings, TrackResult
from lockframe.sequence import Clip


def test_read_ahead_uses_two_buffers_and_preserves_absolute_frame_order():
    info = SimpleNamespace(width=4, height=3)
    track = SimpleNamespace(start=37, end=45, count=9)
    stream = BytesIO(b''.join(bytes([i])*36 for i in range(37, 46)))
    with ThreadPoolExecutor(max_workers=1) as reader:
        addresses = []
        for i, (absolute, pixels) in enumerate(_read_frames(stream, info, track, Event(), reader)):
            assert absolute == i + 37 and np.all(pixels == absolute)
            addresses.append(pixels.ctypes.data)
    assert len(addresses) == 9 and len(set(addresses)) == 2
    assert addresses[::2] == [addresses[0]]*5


def test_truncated_prefetch_rejected_and_cancellation_takes_precedence():
    info = SimpleNamespace(width=4, height=3)
    track = SimpleNamespace(start=12, end=13, count=2)
    with ThreadPoolExecutor(max_workers=1) as reader:
        for cancelled in (False, True):
            cancel = Event()
            frames = _read_frames(BytesIO(bytes(71)), info, track, cancel, reader)
            assert next(frames)[0] == 12
            if cancelled:
                cancel.set()
            with pytest.raises(Cancelled if cancelled else RuntimeError) as caught:
                next(frames)
            if not cancelled:
                assert '14' in str(caught.value)


def clip_copy(tmp_path):
    source = tmp_path / "原片.mp4"
    shutil.copyfile(resource_root() / "assets/demo.mp4", source)
    info = inspect_video(str(source), Event())
    anchor = {0: (.4, .4, .2, .2)}
    track = TrackResult(0, 6, np.full((7, 2), .5), np.tile(anchor[0], (7, 1)),
                        np.ones(7), ['manual'] + ['tracked']*6, anchors=anchor)
    return Clip(info, Settings(acceleration='cpu'), anchor, 0, 6, track)


def test_queue_snapshot_omits_unneeded_resume_and_undo_data(tmp_path):
    clip = clip_copy(tmp_path)
    clip.retrack_previous = clip.track
    clip.tracking_resume = {'not_for_export': Event()}
    task, = prepare_exports([clip], tmp_path)
    assert not task.reason
    clip.track.positions[0] = .1
    stored = pickle.loads(task.snapshot)
    assert stored.retrack_previous is stored.tracking_resume is None
    assert np.all(stored.track.positions[0] == .5)
    assert clip.retrack_previous is clip.track and clip.tracking_resume


def test_replaced_source_never_commits_even_after_video_written(tmp_path):
    clip = clip_copy(tmp_path)
    target = tmp_path / "成品.mp4"
    target.write_bytes(b"keep")

    def mutate_after_render(value, _):
        if value == .9:
            with open(clip.info.path, 'ab') as file:
                file.write(b'changed')

    with pytest.raises(ValueError, match='导出期间'):
        export_video(clip.info, clip.track, clip.settings, str(target), Event(), mutate_after_render)
    assert target.read_bytes() == b'keep' and not list(tmp_path.glob(".lockframe-export-*"))
