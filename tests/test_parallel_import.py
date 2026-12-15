import threading
import time

from lockframe import sequence


def test_parallel_metadata_is_bounded_ordered_and_reports_progress(monkeypatch):
    gate = threading.Barrier(3, timeout=3)
    lock = threading.Lock()
    active = 0
    peak = 0

    def inspect(path, cancel, progress=None):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        if int(path) < 3:
            gate.wait()
        if progress:
            progress(.5)
        time.sleep(.01 * (4 - int(path)))
        with lock:
            active -= 1
        if path == '2':
            raise ValueError('损坏')
        return 'info-' + path

    monkeypatch.setattr(sequence, 'inspect_video', inspect)
    updates = []
    result = sequence.import_many(['0', '1', '2', '3'], threading.Event(),
                                  lambda value, text: updates.append(value), metadata_only=True)
    assert peak == 3
    assert [item['path'] for item in result] == ['0', '1', '2', '3']
    assert result[2]['error'] == '损坏'
    assert updates == sorted(updates) and updates[-1] == 1.


def test_parallel_metadata_cancellation_never_returns_later_gap(monkeypatch):
    cancel = threading.Event()
    first_done = threading.Event()

    def inspect(path, event, progress=None):
        if path == '0':
            return 'first'
        first_done.wait(2)
        if path == '1':
            cancel.set()
        event.wait(1)
        sequence.check_cancel(event)

    monkeypatch.setattr(sequence, 'inspect_video', inspect)
    def progress(value, text):
        if ' · 0 · 100%' in text:
            first_done.set()
    result = sequence.import_many(['0', '1', '2', '3'], cancel, progress, metadata_only=True)
    assert [item['path'] for item in result] == ['0']
