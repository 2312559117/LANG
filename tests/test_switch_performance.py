"""Real Qt switching and bounded prefetch, with a controlled proxy wait."""
from dataclasses import replace
from pathlib import Path
from threading import Event
import subprocess

import numpy as np
import pytest

from lockframe import media, video_pipe
from lockframe.models import TrackResult
from lockframe.proxy_warmup import _Preparation, open_after_warmup
from lockframe.sequence import Clip
from lockframe.thumbnail_check import make_sources, spin
from lockframe.v072_check import activate, wait_job
from lockframe.widgets import qimage
from test_workflow_v9 import source, window


@pytest.mark.parametrize("action", ["cancel", "switch", "changed"])
def test_quick_selection_never_crosses_clips_or_versions(window, tmp_path, monkeypatch, action):
    paths = make_sources(tmp_path)
    original, second, third = [media.import_video(path, Event()) for path in paths]
    first = Clip(original, anchors={0: (.1, .1, .3, .3)})
    target = Clip(replace(second, proxy=""))
    last = Clip(third)
    activate(window, [first, target, last])
    release = Event()

    def delay(path, cancel, progress=None):
        while not release.wait(.01):
            media.check_cancel(cancel)
        return replace(second, fingerprint="replaced")

    monkeypatch.setattr(media, "import_video", delay)
    window._activate_clip(target.id)
    preview = window._quick_preview
    try:
        spin(preview.isVisible)
        assert window.asset_status_bar.source_path == second.path and preview.selectable
        preview.roi_selected.emit((.2, .2, .4, .4))
        assert preview.pending_box and not target.anchors
        if action == "cancel":
            window._cancel()
        elif action == "switch":
            window._activate_clip(last.id)
    finally:
        release.set()
    wait_job(window)
    assert not preview.isVisible() and preview.pending_box is None
    assert not target.anchors and not last.anchors and first.anchors == {0: (.1, .1, .3, .3)}
    expected = {"cancel": first, "switch": last, "changed": target}[action]
    assert window.active_clip_id == expected.id
    assert window.asset_status_bar.source_path == expected.info.path


def test_lookahead_bounded_and_first_open_uses_verified_cache(window, tmp_path, monkeypatch):
    first = Clip(media.import_video(make_sources(tmp_path)[0], Event()))
    clips = [Clip(replace(first.info, path=str(tmp_path / f"cold{i}.avi"), proxy="")) for i in range(5)]
    calls = []
    def warm(path, cancel, progress=None, *, low_priority=False):
        assert low_priority
        calls.append(path)
        return replace(first.info, path=path)
    monkeypatch.setattr(media, "import_video", warm)
    activate(window, [first, *clips])
    service = window._proxy_warmup
    for expected in range(3):
        service.idle.stop()
        service._start_next()
        spin(lambda: service.worker is None)
        assert len(calls) == expected + 1
    service.idle.stop()
    service._start_next()
    assert service.worker is None and calls == [c.info.path for c in clips[:3]]
    assert all(not c.info.proxy for c in clips)


def test_cached_open_checks_source_and_proxy_and_honors_cancel(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCKFRAME_CACHE_DIR", str(tmp_path / "proxy"))
    info = media.import_video(make_sources(tmp_path)[0], Event())
    pending = _Preparation(info.path, info=info, stamp=media.file_fingerprint(info.proxy))
    pending.finished.set()
    calls = []
    monkeypatch.setattr(media, "import_video", lambda *args: calls.append(args[0]))
    assert open_after_warmup(info.path, pending, Event()) is info and not calls
    Path(info.proxy).write_bytes(b"changed")
    open_after_warmup(info.path, pending, Event())
    pending.stamp = media.file_fingerprint(info.proxy)
    Path(info.path).write_bytes(b"new source")
    open_after_warmup(info.path, pending, Event())
    assert calls == [info.path, info.path]
    cancelled = Event()
    cancelled.set()
    with pytest.raises(media.Cancelled):
        open_after_warmup(info.path, pending, cancelled)


def test_hot_switch_does_not_seek_provisional_zero(window, source, monkeypatch):
    active = Clip(source.info)
    clip = Clip(source.info, anchors=source.anchors, end=source.end, track=source.track, frame=18)
    activate(window, [active, clip])
    calls = []
    seek = window._seek
    monkeypatch.setattr(window, "_seek", lambda n: (calls.append(n), seek(n)))
    window._activate_clip(clip.id)
    assert calls == [18] and window.frame_index == 18 and window.track is source.track


def test_batched_matrix_validation_checks_every_chunk():
    n = 4100
    track = TrackResult(0, n-1, np.full((n,2),.5), np.full((n,4),.1),
                        np.ones(n), ["tracked"]*n, homographies=np.tile(np.eye(3), (n,1,1)))
    track.validate(n)
    for matrix in (np.zeros((3,3)), np.diag([1, 1, -1]), [[1,0,0],[0,1,0],[-2,0,1]]):
        track.homographies[-1] = matrix
        with pytest.raises(ValueError, match="退化"):
            track.validate(n)


def test_bgr_image_owns_non_contiguous_pixels():
    pixels = np.zeros((8,14,3), dtype=np.uint8)
    pixels[:] = [12, 77, 199]
    image = qimage(pixels[:, ::2])
    pixels[:] = 0
    assert image.pixelColor(2, 4).getRgb() == (199,77,12,255)


@pytest.mark.parametrize("fallback", [True, False])
def test_raw_pipes_deliver_exact_bytes_and_close_at_eof(monkeypatch, fallback):
    if fallback:
        def unsupported():
            raise OSError("no large pipes")
        monkeypatch.setattr(video_pipe, "_windows_pair", unsupported)
    cmd = [media.find_tool("ffmpeg"), "-v", "error", "-nostdin", "-f", "lavfi",
           "-i", "color=s=64x48:r=1:d=3", "-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1"]
    with video_pipe.open_raw_process(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                     creationflags=media.NO_WINDOW) as process:
        assert len(process.stdout.read()) == 3*64*48*3//2
        assert process.wait(timeout=5) == 0
    cmd = [media.find_tool("ffmpeg"), "-v", "error", "-f", "rawvideo", "-s", "64x48",
           "-pix_fmt", "yuv420p", "-i", "pipe:0", "-f", "null", "-"]
    with video_pipe.open_raw_process(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                     creationflags=media.NO_WINDOW) as process:
        process.stdin.write(bytes(3*64*48*3//2))
        process.stdin.close()
        assert process.wait(timeout=5) == 0
