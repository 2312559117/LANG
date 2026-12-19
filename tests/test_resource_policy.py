"""Throughput settings must preserve tracking semantics and bounded resource use."""
from types import SimpleNamespace
import threading

import numpy as np
import pytest

from lockframe import performance, resource_policy as policy
from lockframe.media import Cancelled
from lockframe.models import Settings
from lockframe.sequence import Clip

GIB = 1024**3


@pytest.fixture(autouse=True)
def high(monkeypatch):
    monkeypatch.setattr(policy, '_enabled', True)


def test_parallel_budget_accounts_for_host_and_clip(monkeypatch):
    monkeypatch.setattr(policy, 'cpu_count', lambda: 16)
    clip = SimpleNamespace(ready=True, settings=Settings(),
                           info=SimpleNamespace(width=2160, height=3840))
    unready = SimpleNamespace(ready=False)
    memory = dict(total=16*GIB, available=10*GIB, used=6*GIB)
    assert policy.parallelism([clip]*10, 8, memory) == 4
    assert policy.parallelism([clip]*3 + [unready]*5, 8, memory) == 3
    assert policy.parallelism([clip]*10, 3, memory) == 3
    assert policy.parallelism([clip]*10, 2, memory) == 2
    assert policy.parallelism([clip]*10, 1, memory) == 1
    assert policy.import_workers(19, memory) == 8
    assert policy.default_threads() == 16
    memory.update(available=GIB, used=15*GIB)
    assert policy.parallelism([clip]*10, 8, memory) == 1
    assert policy.import_workers(19, memory) == 1
    assert policy.parallelism([clip]*10, 8, dict(total=0, available=0, used=0)) == 1
    policy.set_unlocked(False)
    assert policy.default_threads() == 8
    assert policy.import_workers(19, memory) == 3


@pytest.mark.parametrize('requested', [0, 9, True, 3.5])
def test_bad_parallelism_rejected(requested):
    with pytest.raises(ValueError):
        policy.parallelism([], requested, {})


def test_legacy_mode_can_open_high_budget_and_old_settings():
    policy.set_unlocked(False)
    Settings().validate()
    Settings(memory_percent=90, compute_threads=96).validate()
    performance.ComputeOptions(cache_divisor=8).validate()
    for bad in [dict(memory_percent=91), dict(threads=257), dict(cache_divisor=9),
                dict(threads=True), dict(threads=1.5), dict(memory_percent=80.5)]:
        with pytest.raises(ValueError):
            performance.ComputeOptions(**bad).validate()


def test_descending_decode_is_bounded_in_range_and_cancelled(monkeypatch):
    calls = []
    cancel = threading.Event()
    class Reader:
        def __init__(self, path, *, remember):
            assert not remember
        def read(self, index):
            calls.append(index)
            return np.full((8, 8, 3), index, np.uint8)
        def close(self):
            pass
    monkeypatch.setattr(performance, 'FrameReader', Reader)
    monkeypatch.setattr(performance, 'memory_status', lambda: dict(total=4*GIB, used=GIB, available=3*GIB))
    cache = performance.GrayFrameCache('test', performance.ComputeOptions(), cancel)
    cache.max_frames = 4
    cache.read(15)
    frames = list(cache.iter_frames(range(14, 4, -1)))
    assert calls == [15,11,12,13,14,7,8,9,10,5,6]
    assert cache.reverse_blocks == 3 and len(cache.items) == 4
    assert [(i, int(frame[0,0])) for i, frame in frames] == [(i,i) for i in range(14,4,-1)]
    cancel.set()
    with pytest.raises(Cancelled):
        list(cache.iter_frames(range(4,-1,-1)))
    cache.close()
    assert not any(t.name=='tomato-frame-prefetch' for t in threading.enumerate())


def test_real_reverse_track_matches_standard(tmp_path, monkeypatch):
    from lockframe.demo import demo_frame, create_demo
    from lockframe.media import import_video
    from lockframe.tracking import track_video
    monkeypatch.setattr(performance, 'memory_status', lambda: dict(total=4*GIB, used=GIB, available=3*GIB))
    source = str(tmp_path/'reverse.mp4')
    create_demo(source, frames=48, width=480, height=270)
    stop = threading.Event()
    info = import_video(source, stop)
    def run(enabled):
        policy.set_unlocked(enabled)
        return track_video(info, {41: demo_frame(41,480,270)[1]}, 1, 45, stop,
                           resources=performance.ComputeOptions('cpu', 80, 2))
    standard, fast = run(False), run(True)
    assert standard.performance['reverse_blocks'] == 0
    assert fast.performance['reverse_blocks'] == 2
    for name in ('positions', 'boxes', 'confidence', 'states'):
        np.testing.assert_array_equal(getattr(standard, name), getattr(fast, name))


def test_actual_spawned_three_way_tracking(tmp_path, monkeypatch):
    from lockframe import media, sequence
    from lockframe.demo import demo_frame
    import shutil
    monkeypatch.setattr(policy, 'cpu_count', lambda: 16)
    monkeypatch.setattr(sequence, 'memory_status', lambda: dict(total=16*GIB, used=4*GIB, available=12*GIB))
    stop = threading.Event()
    clips = []
    for i in range(3):
        path = tmp_path / f'测试{i}.mp4'
        shutil.copy2(media.resource_root()/'assets/demo.mp4', path)
        info = media.import_video(str(path), stop)
        clips.append(Clip(info, Settings(acceleration='cpu', compute_threads=12),
                          {10:demo_frame(10)[1]}, 0, 35))
    outcome = sequence.run_queue(clips, policy.MAX_WORKERS, stop,
                                 cache_directory=str(tmp_path/'child-cache'))
    actual = []
    for item in clips:
        assert not outcome[item.id]['error']
        track = outcome[item.id]['track']
        assert track.performance['complete'] and track.performance['high_performance']
        assert track.performance['queue_cache_divisor'] == track.performance['queue_workers'] == 3
        assert 1 <= track.performance['queue_threads'] <= 4
        actual.append(track.positions)
    for positions in actual[1:]:
        np.testing.assert_allclose(positions, actual[0], atol=1e-6)
