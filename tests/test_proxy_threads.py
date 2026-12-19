"""Timing and frame-retention contracts for foreground media work."""
import subprocess
import sys
import threading

import numpy as np
import pytest

from lockframe import media, resource_policy


@pytest.mark.parametrize('enabled,background', [(True, False), (False, False), (True, True)])
def test_foreground_wakes_on_process_exit(monkeypatch, enabled, background):
    monkeypatch.setattr(resource_policy, 'unlocked', lambda: enabled)
    monkeypatch.setattr(media, 'find_tool', lambda _: 'ffmpeg')
    waits = []

    class Process:
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            if timeout is not None:
                waits.append('process')
            self.returncode = 0
            return 0

    child = Process()
    cancel = threading.Event()

    def poll_cancel(timeout):
        waits.append('timer')
        child.returncode = 0
        return False

    monkeypatch.setattr(cancel, 'wait', poll_cancel)
    monkeypatch.setattr(media.subprocess, 'Popen', lambda *args, **kwargs: child)
    media.run_ffmpeg([], cancel, low_priority=background)
    assert waits == (['process'] if enabled and not background else ['timer'])


@pytest.mark.parametrize('stop', ['cancel', 'stall'])
def test_unlocked_foreground_reaps_stalled_child(monkeypatch, stop):
    monkeypatch.setattr(resource_policy, 'unlocked', lambda: True)
    monkeypatch.setattr(media, 'find_tool', lambda _: sys.executable)
    children = []
    cancel = threading.Event()
    popen = subprocess.Popen

    timer = threading.Timer(.065, cancel.set)

    def stall(args, **kwargs):
        child = popen([sys.executable, '-c', 'import time; time.sleep(10)'], **kwargs)
        children.append(child)
        if stop == 'cancel':
            timer.start()
        return child

    monkeypatch.setattr(media.subprocess, 'Popen', stall)
    try:
        with pytest.raises(media.Cancelled if stop == 'cancel' else TimeoutError):
            media.run_ffmpeg([], cancel, stall_timeout=1 if stop == 'cancel' else .075)
    finally:
        timer.cancel()
    assert len(children) == 1 and children[0].poll() is not None


def test_sequential_reader_skips_bgr_copy_but_can_repeat_seek():
    path = str(media.resource_root() / 'assets' / 'demo.mp4')
    default = media.FrameReader(path)
    sequential = media.FrameReader(path, remember=False)
    try:
        for index in (0, 1, 1, 4, 2):
            expected = default.read(index)
            actual = sequential.read(index)
            assert np.array_equal(actual, expected)
            assert sequential._last_frame is None
            assert default._last_frame is not None
            expected[:] = 0
            actual[:] = 0
    finally:
        sequential.close()
        default.close()
