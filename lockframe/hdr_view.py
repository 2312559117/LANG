"""Source-clock, dual-pane HDR inspection, independent of 8-bit editing proxies."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QDialog, QHBoxLayout, QLabel, QPushButton,
                               QSlider, QStackedWidget, QVBoxLayout, QWidget)

from .hdr_color import clip_color, linear_input
from .hdr_dxgi import Presenter
from .logging import get_logger
from .media import find_tool, preview_tonemap_filter, NO_WINDOW
from .models import file_fingerprint
from .stabilization import preview_frame

log = get_logger('hdr-view')


class FrameStream:
    """One FFmpeg reader per viewer. Sequential steps reuse the active decoder."""
    def __init__(self, info, native):
        self.info = info
        self.native = native
        factor = min(1., 1280/max(info.width, info.height))
        self.w, self.h = (max(2, round(x*factor/2)*2) for x in (info.width,info.height))
        self.next_index = -1
        self.proc = None
        self.closed = threading.Event()

    def interrupt(self):
        self.closed.set()
        proc = self.proc
        if proc and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass

    def close(self):
        proc, self.proc = self.proc, None
        if proc:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stdout.close()
        self.next_index = -1

    def _open(self, index):
        self.close()
        if file_fingerprint(self.info.path) != self.info.fingerprint:
            raise ValueError('原片已变化，请重新导入')
        vf = f'fps={self.info.fps:.10f},trim=start_frame={index},setpts=PTS-STARTPTS,'
        if self.native:
            # Windows scRGB white 1.0 = 80 cd/m². Convert gamut AND transfer in floating point.
            vf += linear_input(self.info, 80, display_size=(self.w, self.h))
        else:
            vf += preview_tonemap_filter(self.info)+f'scale={self.w}:{self.h},format=bgr24'
        self.proc = subprocess.Popen(
            [find_tool('ffmpeg'), '-nostdin','-v','error','-i',self.info.path,
             '-map','0:v:0','-an','-dn','-sn','-vf',vf,'-threads','2','-fps_mode','passthrough',
             '-pix_fmt','gbrpf32le' if self.native else 'bgr24','-f','rawvideo','pipe:1'],
            stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,creationflags=NO_WINDOW)
        self.next_index = index
        if self.closed.is_set():
            self.interrupt()

    def read(self, index):
        if self.closed.is_set() or not 0 <= index < self.info.frames:
            raise ValueError('HDR 预览已关闭或帧号超出范围')
        if index != self.next_index:
            self._open(index)
        n = self.w*self.h*(12 if self.native else 3)
        data = self.proc.stdout.read(n)
        if len(data) != n:
            self.close()
            raise ValueError('HDR 源帧读取中断，请检查素材或改用编辑预览')
        self.next_index = index+1
        if not self.native:
            return np.frombuffer(data, np.uint8).reshape(self.h, self.w, 3)
        g,b,r = np.frombuffer(data, '<f4').reshape(3, self.h, self.w)
        return cv2.merge((r,g,b))

    def pair(self, index, plan, start, sizes):
        left = self.read(index)
        right = left
        if plan is not None and 0 <= index-start < len(plan.matrices):
            right = preview_frame(left, self.info, plan, index-start)
        return tuple(_fit(frame, size, self.native) for frame, size in zip((left,right),sizes))


def _fit(frame, size, native):
    w,h = size
    scale = min(w/frame.shape[1], h/frame.shape[0])
    tw,th = max(1,round(frame.shape[1]*scale)), max(1,round(frame.shape[0]*scale))
    x,y = (w-tw)//2,(h-th)//2
    scaled = cv2.resize(frame,(tw,th),interpolation=cv2.INTER_LINEAR)
    if native:
        canvas = np.zeros((h,w,4),np.float16)
        canvas[:,:,3] = 1
        canvas[y:y+th,x:x+tw,:3] = scaled  # retain negative wide-gamut components and values > 1
    else:
        canvas = np.zeros((h,w,3),np.uint8)
        canvas[y:y+th,x:x+tw] = scaled
    return canvas


class _Surface(QWidget):
    def __init__(self):
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        self.setAttribute(Qt.WidgetAttribute.WA_PaintOnScreen)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)

    def paintEngine(self):
        return None

    def paintEvent(self, event):
        pass


class _Pane(QStackedWidget):
    def __init__(self):
        super().__init__()
        self.surface = _Surface()
        self.sdr = QLabel()
        self.sdr.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sdr.setStyleSheet('background:#080808')
        self.sdr.setMinimumSize(1,1)
        self.addWidget(self.surface)
        self.addWidget(self.sdr)
        self.presenter = None

    def dimensions(self):
        dpr = self.devicePixelRatioF()
        # Bounded presentation buffers, including on high-DPI displays.
        scale = min(dpr, 1920/max(self.width(), self.height(), 1))
        return max(2, round(self.width()*scale)), max(2,round(self.height()*scale))

    def setup(self):
        self.setCurrentWidget(self.surface)
        if self.presenter is None:
            self.presenter = Presenter(int(self.surface.winId()), *self.dimensions())
        return self.presenter.hdr_active()

    def stop(self):
        if self.presenter:
            self.presenter.close()
            self.presenter = None
        self.setCurrentWidget(self.sdr)

    def show_frame(self, frame):
        if self.presenter:
            self.presenter.present(frame)
        else:
            h,w = frame.shape[:2]
            img = QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888)
            pix = QPixmap.fromImage(img)
            pix.setDevicePixelRatio(w/max(self.width(),1))
            self.sdr.setPixmap(pix)


class HdrInspector(QDialog):
    """One in-flight decode, one pending seek. Stale completions never reach either pane."""
    def __init__(self, parent, info, index, plan=None, start=0):
        super().__init__(parent)
        self.setWindowTitle('HDR 双预览 · 原片与构图')
        self.resize(1120,680)
        self.info, self.plan, self.start = info, plan, start
        self.panes = (_Pane(),_Pane())
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(clip_color(info)+'   ·   源时间检查，静音，不应用变速'))
        self.status = QLabel('正在检查显示器…')
        layout.addWidget(self.status)
        row = QHBoxLayout()
        self.right_title = QLabel()
        for pane, title in zip(self.panes,(QLabel('原片'),self.right_title)):
            column = QVBoxLayout()
            column.addWidget(title)
            column.addWidget(pane,1)
            row.addLayout(column,1)
        layout.addLayout(row,1)
        bar = QHBoxLayout()
        self.play = QPushButton('播放')
        self.play.setCheckable(True)
        self.play.setAutoDefault(False)
        self.play.toggled.connect(self._play_changed)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0,info.frames-1)
        self.slider.setValue(index)
        self.slider.sliderPressed.connect(lambda:self.play.setChecked(False))
        self.slider.valueChanged.connect(self._request)
        self.clock = QLabel()
        self.clock.setMinimumWidth(160)
        bar.addWidget(self.play)
        for label,step in [('上一帧',-1),('下一帧',1)]:
            button = QPushButton(label)
            button.setAutoDefault(False)
            button.clicked.connect(lambda _,s=step:self._step(s))
            bar.addWidget(button)
        bar.addWidget(self.slider,1)
        bar.addWidget(self.clock)
        layout.addLayout(bar)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='HDR')
        self.reader = self.future = self.pending = None
        self.shown = -1
        self.deadline = self.check_at = 0
        self.refresh = QTimer(self)
        self.refresh.setSingleShot(True)
        self.refresh.timeout.connect(self._resized)
        self.timer = QTimer(self)
        self.timer.setInterval(12)
        self.timer.timeout.connect(self._tick)
        self.finished.connect(self.shutdown)
        self.timer.start()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if getattr(self,'reader',None):
            self.refresh.start(150)

    def _resized(self):
        if not self.reader:
            return
        if self.reader.native:
            for pane in self.panes:
                pane.stop()
            self._configure()
        else:
            self._request(self.slider.value())

    def _play_changed(self, playing):
        self.play.setText('暂停' if playing else '播放')
        if playing and self.slider.value()==self.slider.maximum():
            self.slider.setValue(0)

    def _step(self, step):
        self.play.setChecked(False)
        self.slider.setValue(self.slider.value()+step)

    def _request(self, index):
        self.pending = index
        if self.reader and self.future and index != self.inflight:
            self.reader.interrupt()

    def _configure(self, force_sdr=False):
        native = False
        if not force_sdr and sys.platform=='win32' and QApplication.platformName()=='windows':
            try:
                native = all(p.setup() for p in self.panes)
            except (OSError, ValueError, AttributeError) as error:
                log.warning('HDR 显示不可用：%s',error)
        if not native:
            for p in self.panes:
                p.stop()
        if self.reader:
            self.reader.interrupt()
            self.pool.submit(self.reader.close)
        self.reader = FrameStream(self.info, native)
        self.status.setText('Windows HDR · 原生亮度 · 线性 scRGB / FP16' if native else
                            'SDR 映射预览 · 请检查 Windows HDR 开关及显示器，切换后重新打开此窗口')
        self.pending = self.slider.value()
        self.check_at = time.monotonic()+1

    def _tick(self):
        now = time.monotonic()
        if not self.reader:
            self._configure()
        if self.reader.native and now >= self.check_at:
            self.check_at = now+1
            try:
                if not all(p.presenter.hdr_active() for p in self.panes):
                    self._configure(True)
            except OSError:
                self._configure(True)
        if self.future:
            if not self.future.done():
                if now-self.began > 45:
                    self.reader.interrupt()
                return
            future, self.future = self.future, None
            if self.pending is None:
                try:
                    frames = future.result()
                    for pane, frame in zip(self.panes,frames):
                        pane.show_frame(frame)
                except Exception as error:
                    log.exception('双预览失败')
                    if self.reader.native:
                        self._configure(True)
                    else:
                        self.status.setText(str(error))
                        self.play.setChecked(False)
                    return
                self.shown = self.inflight
                active = self.plan is not None and 0 <= self.shown-self.start < len(self.plan.matrices)
                self.right_title.setText('构图效果' if active else '未应用构图 · 原片对照')
                self.clock.setText(f'{self.shown+1} / {self.info.frames}    {self.shown/self.info.fps:.3f} 秒')
                self.deadline = self.began+1/self.info.fps
        if self.pending is None and self.play.isChecked() and now >= self.deadline:
            if self.slider.value() == self.slider.maximum():
                self.play.setChecked(False)
            else:
                self.slider.setValue(self.slider.value()+1)
        if self.pending is not None and not self.slider.isSliderDown():
            if self.reader.closed.is_set():
                self.pool.submit(self.reader.close)
                self.reader = FrameStream(self.info,self.reader.native)
            self.inflight,self.pending = self.pending,None
            self.began = now
            sizes = tuple(p.presenter.size if p.presenter else p.dimensions() for p in self.panes)
            self.future = self.pool.submit(self.reader.pair,self.inflight,self.plan,self.start,sizes)

    def shutdown(self, *args):
        self.timer.stop()
        self.refresh.stop()
        if self.reader:
            self.reader.interrupt()
            self.pool.submit(self.reader.close)
            self.reader = None
        self.pool.shutdown(wait=True)
        for p in self.panes:
            p.stop()


def inspect_hdr(window):
    plan = window.plan if window.track and not window._region_stale() and not window._sections_stale() else None
    dialog = HdrInspector(window,window.info,window.frame_index,plan,window.track.start if plan else 0)
    try:
        dialog.exec()
        if dialog.shown >= 0 and window.info is dialog.info:
            window._seek(dialog.shown)
    finally:
        dialog.shutdown()
        dialog.deleteLater()
