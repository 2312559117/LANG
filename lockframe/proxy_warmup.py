"""One low-priority worker, bounded lookahead and verified proxy handoff."""
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
import shutil
import threading

from PySide6.QtCore import QObject, QTimer

from . import media
from .logging import get_logger
from .workers import Job


@dataclass
class _Preparation:
    path: str
    finished: threading.Event = field(default_factory=threading.Event)
    fraction: float = 0.
    info: object = None
    stamp: str = ""

    def valid_info(self):
        try:
            if (self.info and self.info.path == self.path
                    and Path(self.info.proxy).parent == media.cache_root()
                    and media.file_fingerprint(self.info.proxy) == self.stamp
                    and media.file_fingerprint(self.path) == self.info.fingerprint):
                return self.info
        except OSError:
            pass
        return None

    def _report(self, fraction):
        self.fraction = fraction

    def run(self, cancel, progress=None):
        try:
            # Speculative work should leave room for user-requested operations.
            if shutil.disk_usage(media.cache_root()).free >= 512 * 1024**2:
                self.info = media.import_video(self.path, cancel, self._report, low_priority=True)
                self.stamp = media.file_fingerprint(self.info.proxy)
                return self.info
        finally:
            self.finished.set()


def open_after_warmup(path, preparation, cancel, progress=None):
    same_source = preparation.path == path
    while not preparation.finished.wait(.05):
        media.check_cancel(cancel)
        if same_source and progress:
            progress(preparation.fraction)
    media.check_cancel(cancel)
    if same_source:
        ready = preparation.valid_info()
        if ready is not None:
            if progress:
                progress(1.)
            return ready
    return media.import_video(path, cancel, progress)


class ProxyWarmup(QObject):
    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.worker = None
        self.preparation = None
        self.done = OrderedDict()
        self.attempted = set()
        self.origin = None
        self.current_key = None
        self.cancelled_selection = None
        self.closed = False
        self.idle = QTimer(self)
        self.idle.setSingleShot(True)
        self.idle.setInterval(650)
        self.idle.timeout.connect(self._start_next)

    def schedule(self):
        if not self.closed and self.worker is None and not self.idle.isActive():
            self.idle.start()

    def _start_next(self):
        host = self.host
        if (self.closed or self.worker is not None or host.busy or host.timer.isActive()
                or not host.isVisible() or host.isMinimized()
                or getattr(getattr(host, "export_queue", None), "running", False)
                or getattr(getattr(host, "_clip_preview", None), "running", False)):
            return
        index = next((i for i, clip in enumerate(host.clips) if clip.id == host.active_clip_id), -1)
        if index < 0 or index + 1 >= len(host.clips):
            return
        current = host.clips[index]
        if self.origin != current.id:
            self.origin = current.id
            self.attempted.clear()
        # Warm short clips serially, never the whole import or several encoders
        # at once. Longer clips are only eligible as the immediate neighbour.
        budget = 2400
        for offset, following in enumerate(host.clips[index + 1:index + 4]):
            info = following.info
            if info.proxy or following.status.startswith("读取失败"):
                continue
            if offset and info.frames > budget:
                continue
            budget -= info.frames
            key = (current.id, following.id, info.path, info.fingerprint)
            if key in self.attempted or key[:2] == self.cancelled_selection:
                continue
            if info.path in self.done and self.done[info.path].info.fingerprint == info.fingerprint:
                continue
            break
        else:
            return
        self.current_key = key
        self.attempted.add(key)
        self.preparation = _Preparation(info.path)
        self.worker = Job(self.preparation.run, parent=self)
        self.worker.finished.connect(self._finished)
        get_logger("preview").info("后台预加载下一条素材预览 file=%s", Path(info.path).name)
        self.worker.start()

    def before_open(self, path):
        self.idle.stop()
        if self.preparation is not None and self.preparation.path != path:
            self.interrupt()
        cached = self.done.pop(path, None)
        return cached or self.preparation

    def interrupt(self):
        self.idle.stop()
        if self.worker is not None and not self.preparation.finished.is_set():
            self.worker.cancel()

    def cancel_selection(self, clip_id):
        self.cancelled_selection = self.host.active_clip_id, clip_id
        self.interrupt()

    def _finished(self):
        worker, self.worker = self.worker, None
        preparation, self.preparation = self.preparation, None
        if worker.cancel_event.is_set():
            self.attempted.discard(self.current_key)
        elif preparation.info is not None and preparation.stamp:
            self.done[preparation.path] = preparation
            while len(self.done) > 8:
                self.done.popitem(last=False)
        worker.deleteLater()
        self.schedule()

    def close(self):
        self.closed = True
        self.interrupt()
        return self.worker is None
