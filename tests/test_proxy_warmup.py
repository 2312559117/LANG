from dataclasses import replace
from pathlib import Path
import threading

from lockframe import media
from lockframe.sequence import Clip
from lockframe.thumbnail_check import make_sources, spin
from lockframe.v072_check import activate, wait_job
from test_workflow_v9 import window


def test_latest_switch_replaces_pending_preview_without_duplicate_prefetch(window, tmp_path, monkeypatch):
    token = threading.Event()
    paths = make_sources(tmp_path / "源素材")
    first, second, third = [media.import_video(path, token) for path in paths]
    second, third = [Clip(replace(info, proxy="")) for info in (second, third)]
    ready_second, ready_third = [media.import_video(path, token) for path in paths[1:]]
    entered = threading.Event()
    background_finished = threading.Event()
    calls = []

    def prepare(path, cancel, progress=None, *, low_priority=False):
        calls.append((Path(path).name, low_priority))
        if low_priority:
            entered.set()
            assert cancel.wait(5)
            background_finished.set()
            media.check_cancel(cancel)
        assert background_finished.is_set()
        return ready_second if path == second.info.path else ready_third

    activate(window, [Clip(first), second, third])
    monkeypatch.setattr(media, "import_video", prepare)
    warmup = window._proxy_warmup
    warmup._start_next()
    assert entered.wait(3)
    window._activate_clip(second.id)
    window._activate_clip(third.id)
    window._activate_clip(second.id)
    wait_job(window)
    assert calls == [(Path(paths[1]).name, True), (Path(paths[1]).name, False)]
    assert window.active_clip_id == second.id and not third.info.proxy
    assert window.info.path == ready_second.path and window.canvas.source_image is not None


def test_playback_and_close_cancel_warmup_without_touching_active_clip(window, tmp_path, monkeypatch):
    token = threading.Event()
    first_path, second_path, _ = make_sources(tmp_path / "关闭测试")
    first = Clip(media.import_video(first_path, token))
    second = Clip(media.inspect_video(second_path, token))
    calls = []

    def prepare(path, cancel, progress=None, *, low_priority=False):
        assert low_priority
        calls.append(path)
        assert cancel.wait(5)
        media.check_cancel(cancel)

    activate(window, [first, second])
    monkeypatch.setattr(media, "import_video", prepare)
    warmup = window._proxy_warmup
    warmup._start_next()
    spin(lambda: len(calls) == 1)
    window._toggle_play()
    assert window.timer.isActive()
    spin(lambda: warmup.worker is None)
    warmup._start_next()
    assert warmup.worker is None
    window._stop_play()
    warmup._start_next()
    spin(lambda: len(calls) == 2)
    window._confirm_discard = lambda: True
    window.close()
    spin(lambda: not window.isVisible() and warmup.worker is None)
    assert window.active_clip_id == first.id and not second.info.proxy
