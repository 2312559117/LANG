"""Offline HDR acceptance using generated media only. No Dolby Vision RPU is synthesized."""
from pathlib import Path
import struct
import threading
import time


def apple_like_clip(directory):
    """A rotated HLG base layer with AAC and a DV 8.4 configuration record.

    Tests stream classification and compatible-layer processing. There are no per-frame
    dynamic metadata packets, and this must never be described as phone camera evidence.
    """
    from .media import find_tool
    from .retime_frames import run_process
    base = directory/'HLG-base.mov'
    rotated = directory/'HLG-rotated.mov'
    fixture = directory/'模拟手机 8.4.mov'
    cmd = [find_tool('ffmpeg'),'-v','error','-y']
    run_process(cmd+['-f','lavfi','-i','testsrc2=s=320x180:r=24:d=0.5',
        '-pix_fmt','yuv420p10le','-c:v','libx265','-preset','ultrafast','-x265-params',
        'pools=2:frame-threads=2:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:cll=0',
        '-color_primaries','bt2020','-color_trc','arib-std-b67','-colorspace','bt2020nc',
        '-tag:v','hvc1',str(base)],threading.Event())
    run_process(cmd+['-display_rotation:v:0','90','-i',str(base),'-f','lavfi','-i',
        'sine=frequency=800:duration=0.5','-map','0:v','-map','1:a','-c:v','copy',
        '-tag:v','hvc1','-c:a','aac',str(rotated)],threading.Event())
    # The generated MOV has a trailing moov, so the media offsets remain unchanged.
    data = bytearray(rotated.read_bytes())
    offset = data.index(b'moov')
    assert offset > data.index(b'mdat')
    atom = struct.pack('>I4s',32,b'dvvC') + bytes([1,0,16,21,64]) + bytes(19)
    for name in [b'moov',b'trak',b'mdia',b'minf',b'stbl',b'stsd',b'hvc1']:
        offset = data.index(name,offset)
        size = struct.unpack_from('>I',data,offset-4)[0]
        struct.pack_into('>I',data,offset-4,size+len(atom))
    data[offset-4+size:offset-4+size] = atom
    fixture.write_bytes(data)
    return fixture


def still_track(info):
    import numpy as np
    from .models import TrackResult
    n = info.frames
    return TrackResult(0,n-1,np.tile([.5,.5],(n,1)),np.tile([.25,.25,.5,.5],(n,1)),
        np.ones(n),['manual']+['tracked']*(n-1),anchors={0:(.25,.25,.5,.5)})


def check_color(window, directory):
    import numpy as np
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from .hdr_color import PQ, HLG
    from .hdr_view import HdrInspector, FrameStream
    from .sequence import Clip
    from .v072_check import activate
    from .models import Settings
    from .media import import_video, probe
    from .export import export_video
    from .retime_frames import probe_native
    from .stabilization import build_plan
    cancel = threading.Event()
    info = import_video(str(apple_like_clip(directory)),cancel)
    assert info.dynamic_hdr=='Dolby Vision 8.4' and info.color_transfer==HLG and info.bit_depth==10
    assert info.has_audio and (info.width,info.height,info.frames)==(180,320,12)
    tr = still_track(info)
    cfg = Settings(resolution=0, target_x=.4)
    clip = Clip(info,cfg,tr.anchors,0,11,track=tr)
    activate(window,[clip])
    QApplication.processEvents()
    assert window.hdr_view_button.isVisible() and window.output_color_combo.count()==4
    assert window.clip_list.item(0).data(Qt.ItemDataRole.UserRole+1)['color']=='DV 8.4'
    old = window.track
    encoders = {}
    for mode,transfer in [('source',HLG),('hdr10',PQ),('hlg',HLG),('sdr','bt709')]:
        window.output_color_combo.setCurrentIndex(window.output_color_combo.findData(mode))
        assert window.track is old and window.settings().output_color==mode
        out = directory/f'兼容-{mode}.mp4'
        report = export_video(info,tr,window.settings(),str(out),cancel)
        product = probe(str(out))
        assert product.has_audio and (product.width,product.height)==(180,320)
        assert product.color_transfer==transfer and product.bit_depth==(8 if mode=='sdr' else 10)
        assert product.color_primaries==('bt709' if mode=='sdr' else 'bt2020')
        assert not product.dynamic_hdr and report['color_note'] and report['frames']==12
        assert probe_native(out,cancel)['codec_name']==('h264' if mode=='sdr' else 'hevc')
        encoders[mode] = report['encoder']
    reader = FrameStream(info, True)
    try:
        rgb = reader.read(0)
        assert np.isfinite(rgb).all() and rgb.max()>1
    finally:
        reader.close()
    dialog = HdrInspector(window,info,0,build_plan(info,tr,cfg))
    dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    try:
        dialog.show()
        for frame in (0,4,2):
            dialog.slider.setValue(frame)
            deadline=time.monotonic()+12
            while dialog.shown!=frame and time.monotonic()<deadline:
                QApplication.processEvents()
                time.sleep(.01)
            assert dialog.shown==frame, dialog.status.text()
        dialog.play.setChecked(True)
        deadline = time.monotonic()+12
        while dialog.shown != info.frames-1 and time.monotonic()<deadline:
            QApplication.processEvents()
            time.sleep(.01)
        assert dialog.shown == info.frames-1
        native = dialog.reader.native
    finally:
        dialog.close()
        dialog.shutdown()
    return dict(generated_dv84_config=True, camera_original=False, dynamic_metadata_preserved=False,
                rotation_and_audio=True, modes=encoders, hdr_float_max=float(rgb.max()),
                windows_hdr_active=native, dual_inspection=True)


def check_native_screen(folder):
    """Run against the actual Qt platform without showing the user's projects."""
    import json
    import traceback
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt, QSettings
    from . import app, __version__
    directory = Path(folder)
    directory.mkdir(parents=True, exist_ok=True)
    original = app.QSettings
    report = dict(version=__version__,ok=False)
    window = None
    try:
        app.QSettings = lambda *args: QSettings(str(directory/'check.ini'),QSettings.Format.IniFormat)
        window = app.MainWindow()
        window._confirm_discard = lambda:True
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.resize(1560,960)
        window.show()
        report['checks'] = check_color(window,directory)
        report['ok'] = True
    except Exception:
        report['error'] = traceback.format_exc()
    finally:
        if window is not None:
            window.close()
            QApplication.processEvents()
        app.QSettings = original
    (directory/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    return 0 if report['ok'] else 1
