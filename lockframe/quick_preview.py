"""Display the first source frame without waiting for the complete CFR file."""
from dataclasses import replace
from pathlib import Path
import time

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QLabel

from .logging import get_logger
from .original_preview import OriginalPreview
from .widgets import PreviewCanvas


class QuickPreview(PreviewCanvas):
    """A provisional selection belongs exclusively to this pending open.

    The previous workspace, undo history and results stay intact until the
    exact CFR proxy has been validated. Never track on estimated frame counts.
    """
    def __init__(self, host):
        super().__init__(host.canvas)
        self.hide()
        self.host = host
        self.ad_style = True
        self.persistent_compare = True
        self.key = None
        self.token = None
        self.pending_box = None
        self.loader = OriginalPreview(self, budget=8 * 1024**2)
        self.loader._debounce.setInterval(35)
        self.loader.ready.connect(self._loaded)
        self.roi_selected.connect(self._selected)
        self.note = QLabel(self)
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.note.setStyleSheet("background:#211e1b;color:#ffd4ac;padding:6px;border-radius:4px")
        self.selection_rejected.connect(self._message)
        host.canvas.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Resize and self.key:
            self.setGeometry(watched.rect())
            self._position_note()
        return False

    def _position_note(self):
        self.note.adjustSize()
        self.note.move(max(6, (self.width() - self.note.width()) // 2),
                       max(0, self.height() - self.note.height() - 10))

    def _message(self, text):
        self.note.setText(text)
        self._position_note()

    def begin(self, clip):
        self.reset()
        if clip.frame != 0 or clip.start != 0:
            return
        info = clip.info
        self.started = time.perf_counter()
        self.key = (clip.id, info.path, info.fingerprint)
        self.selectable = (not clip.anchors and clip.track is None and not clip.section_tracking
                           and clip.settings.tracking_mode == "normal"
                           and clip.settings.target_shape in ("rectangle", "ellipse"))
        self.selection_shape = clip.settings.target_shape
        self.selection_mode = self.host.canvas.selection_mode
        self.point_size = self.host.canvas.point_size
        self.setGeometry(self.host.canvas.rect())
        self.reset_view()
        # Same fps/rotation/tonemap as inspection. A single downsized frame
        # avoids sending 24 MiB of 4K BGR through a pipe on every cold click.
        factor = min(1., 1280 / max(info.width, info.height))
        scaled = replace(info, width=max(2, round(info.width * factor / 2) * 2),
                         height=max(2, round(info.height * factor / 2) * 2))
        self.loader.request(scaled, (0,))
        self.token = (self.loader.identity(scaled), (0,))

    def _loaded(self, token):
        worker = self.host.worker
        if (not self.key or token != self.token or not worker or worker.cancel_event.is_set()
                or self.host._clip_preview_target != self.key[0] or self.loader.error):
            return
        frames = self.loader.frames_for_token(token)
        if not frames:
            return
        clip = self.host._clip(self.key[0])
        if clip is None or clip.info.path != self.key[1] or clip.info.fingerprint != self.key[2]:
            return
        self.set_frames(frames[0])
        self.host.asset_status_bar.set_info(clip.info, context="首帧预览")
        self.host.preview_note.setText("正在准备完整预览 · 时间线将在就绪后切换")
        self.host.preview_note.setToolTip(self.host.preview_note.text())
        hint = "可在左侧提前框选目标" if self.selectable else "正在准备完整预览"
        self._message(f"首帧预览  ·  {hint}")
        self.show()
        self.raise_()
        get_logger("preview").info("首帧可见 file=%s ms=%.1f selectable=%s",
                                   Path(self.key[1]).name, 1000*(time.perf_counter()-self.started), self.selectable)

    def _selected(self, box):
        if not self.selectable or not self.key or self.source is None:
            return
        if min(box[2]*self.source.shape[1], box[3]*self.source.shape[0]) < 12:
            self.box = self.pending_box
            self._message("选区太小，请重新框选清晰的细节")
            return
        self.box = self.pending_box = tuple(box)
        self._message("已暂存首帧选区  ·  预览就绪后可开始跟踪")
        self.update()

    @property
    def dragging(self):
        return self.isVisible() and (self.drag_start is not None or self._edit is not None)

    def finish(self, clip):
        box = None
        if (clip is not None and self.key == (clip.id, clip.info.path, clip.info.fingerprint)
                and not clip.anchors and not clip.track and clip.frame == clip.start == 0):
            box = self.pending_box
        self.reset()
        return box

    def reset(self):
        self.hide()
        self.reset_view()
        self.loader.clear()
        self.key = self.pending_box = self.token = None
        self.set_frames(None)
