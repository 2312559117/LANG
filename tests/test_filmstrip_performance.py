"""Exercise the timeline worker's pixel identity, cancellation and row reuse."""
from collections import OrderedDict
from dataclasses import replace

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from lockframe import timeline_media as timeline
from lockframe.media import Cancelled
from lockframe.models import VideoInfo, file_fingerprint
from lockframe.sequence import Clip
from lockframe.thumbnail_check import spin
from lockframe.thumbnail_queue import ThumbnailQueue


@pytest.fixture
def captures(monkeypatch):
    opened = []

    class Capture:
        bad_timestamp = False
        short_gop = False
        on_grab = None

        def __init__(self, *args):
            self.next = 0
            self.seeks = []
            self.grabs = []
            self.released = False
            opened.append(self)

        def isOpened(self):
            return True

        def set(self, prop, millis):
            assert prop == cv2.CAP_PROP_POS_MSEC
            self.next = round(millis / 100)
            self.seeks.append(self.next)

        def get(self, prop):
            if prop == cv2.CAP_PROP_POS_MSEC:
                return (self.next - 1) * 100 + (51 if self.bad_timestamp and self.next == 3 else 0)
            assert prop == cv2.CAP_PROP_FRAME_TYPE
            return ord('I' if self.next == 1 or self.short_gop else 'P')

        def grab(self):
            self.grabs.append(self.next)
            if self.on_grab:
                self.on_grab()
            self.next += 1
            return True

        def retrieve(self):
            return True, np.full((32, 48, 3), self.next - 1, np.uint8)

        def read(self):
            self.next += 1
            return self.retrieve()

        def release(self):
            self.released = True

    monkeypatch.setattr(timeline.cv2, 'VideoCapture', Capture)
    return Capture, opened


def request_for(identity='clip-a', end=16, count=4, width=48):
    source = timeline.MediaSource(identity, identity, identity, 10., 250, False)
    return timeline.make_request(source, 0, end, count=count, pixel_size=(width, 32))


def test_nearby_tiles_walk_once_and_keep_the_exact_sample_frames(captures):
    _, opened = captures
    request = request_for()
    images = timeline.read_film(request, timeline.WorkCancel())
    assert [a[0, 0, 0] for a in images] == [0, 5, 10, 15]
    assert opened[0].seeks == [] and opened[0].grabs == list(range(1, 16))
    timeline.read_film(request_for(end=201, count=3), timeline.WorkCancel())
    assert opened[1].seeks == [100, 200] and not opened[1].grabs


@pytest.mark.parametrize('reason', ['bad_timestamp', 'short_gop'])
def test_uneven_timestamps_and_intra_frames_revert_to_time_seek(captures, reason):
    capture, opened = captures
    setattr(capture, reason, True)
    result = timeline.read_film(request_for(), timeline.WorkCancel())
    assert [a[0, 0, 0] for a in result] == [0, 5, 10, 15]
    assert opened[0].seeks == [5, 10, 15]


def test_cancel_mid_gap_keeps_completed_tiles_only_and_validates_every_key(captures):
    capture, opened = captures
    tiles = OrderedDict()
    token = timeline.WorkCancel(tiles)
    capture.on_grab = token.cancel
    request = request_for()
    with pytest.raises(Cancelled):
        timeline.read_film(request, token)
    assert opened[0].released and opened[0].grabs == [1] and len(tiles) == 1
    capture.on_grab = None
    images = timeline.read_film(request, timeline.WorkCancel(tiles))
    assert opened[1].seeks == [5]
    again = timeline.read_film(replace(request, bins=128), timeline.WorkCancel(tiles))
    assert all(a is b for a, b in zip(images, again)) and len(opened) == 2
    timeline.read_film(request_for(width=20), timeline.WorkCancel(tiles))
    timeline.read_film(request_for(identity='clip-b'), timeline.WorkCancel(tiles))
    assert len(opened) == 4
    for i in range(40):
        timeline.read_film(request_for(str(i), count=1), timeline.WorkCancel(tiles))
    assert len(tiles) <= 32


def test_recheck_skips_unchanged_visible_rows_but_redelivers_missing_and_restored(tmp_path):
    app = QApplication.instance() or QApplication([])
    path = tmp_path / '素材.mp4'
    path.write_bytes(b'original')
    clip = Clip(VideoInfo(str(path), 80, 40, 10, .3, frames=3, fingerprint=file_fingerprint(str(path))))
    calls, received = [], []
    queue = ThumbnailQueue(decoder=lambda *a: calls.append(a) or b'jpeg', entries=0)
    queue.ready.connect(lambda *a: received.append(a))
    try:
        queue.sync([clip])
        spin(lambda: len(received) == 1)
        queue.recheck([clip], changes_only={clip.id})
        spin(lambda: queue.statistics()['unchanged'] == 1 and not queue._running)
        assert len(received) == len(calls) == 1
        queue.recheck([clip], changes_only=set())
        spin(lambda: len(received) == 2)
        assert len(calls) == 2
        moved = path.rename(tmp_path / '移开.mp4')
        queue.recheck([clip], changes_only={clip.id})
        spin(lambda: len(received) == 3)
        assert received[-1][3] and not received[-1][2]
        moved.rename(path)
        queue.recheck([clip], changes_only={clip.id})
        spin(lambda: len(received) == 4)
        assert received[-1][2] and not received[-1][3]
        queue.sync([])
        assert not queue._sent
    finally:
        queue.close()
        app.processEvents()
