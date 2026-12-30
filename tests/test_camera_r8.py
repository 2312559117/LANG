"""EOS R8 file handling and isolated analysis, independent of real-camera availability."""
from dataclasses import replace
from pathlib import Path
import struct
from threading import Event

import numpy as np
import pytest

from lockframe import camera, camera_check, hdr_color, media, retime_renderer
from lockframe.models import Settings, VideoInfo
from lockframe.sequence import Clip, read_sequence, save_sequence
from lockframe.tracking import track_video


def _atom(name, data):
    return struct.pack(">I4s", len(data)+8, name) + data


def test_identity_uses_metadata_only(tmp_path):
    f = tmp_path / "Canon EOS R8.MP4"
    model = b"Canon EOS R8" + bytes(1)
    f.write_bytes(_atom(b"mdat", model))
    stream = {"codec_name": "hevc"}
    assert not camera.camera_metadata(f, {}, stream)["camera_model"]
    f.write_bytes(_atom(b"moov", _atom(b"udta", _atom(b"CNTH", _atom(b"CNDA", model)))))
    assert camera.camera_metadata(f, {}, stream)["camera_model"] == "Canon EOS R8"
    f.write_bytes(_atom(b"moov", struct.pack(">I4s", 2, b"CNTH") + model))
    assert not camera.camera_metadata(f, {}, stream)["camera_model"]
    assert camera.camera_metadata(f, {"tags":{"com.apple.quicktime.model":"EOS R8"}}, stream)["camera_model"]
    assert not camera.camera_metadata(f, {"tags":{"model":"Canon EOS R80"}}, stream)["camera_model"]


@pytest.mark.parametrize("fmt", ["yuv422p10le", "p210le"])
@pytest.mark.parametrize("depth", ["N/A", "0", None, "8", "10"])
def test_missing_or_wrong_raw_sample_depth_cannot_downgrade_422(fmt,depth):
    meta = media.native_metadata({"pix_fmt":fmt,"bits_per_raw_sample":depth})
    assert meta["bit_depth"] == 10
    info = VideoInfo("MVI_0001.MP4",3840,2160,50,3,**meta)
    assert camera.high_422(info) and not info.canon_log3 and not info.hdr
    assert "Log" not in hdr_color.clip_color(info)
    assert "4:2:2" in hdr_color.output_label(info, "source")
    assert "4:2:2" not in hdr_color.output_label(info, "sdr")
    assert hdr_color.compatibility_note(info, "source") == ""


def test_pq_has_priority_over_log_and_lut_is_bounded():
    tags = {"tags":{"model":"Canon EOS R8","gamma":"Canon Log 3"}}
    hints = camera.camera_metadata("",tags,{"color_transfer":hdr_color.PQ})
    info = VideoInfo("a.mp4",3840,2160,50,5,hdr=True,pixel_format="yuv422p10le",bit_depth=10,
                     color_transfer=hdr_color.PQ, **hints)
    assert not info.canon_log3 and camera.analysis_profile(info)=="native-422-proxy-v1"
    assert "Log" not in hdr_color.clip_color(info)
    assert not camera.analysis_profile(replace(info, pixel_format="yuv420p10le"))
    lut = camera.contrast_lut()
    assert lut[0] == 0 and lut[-1] == 255 and np.all(np.diff(lut.astype(int))>=0)
    assert int(lut[128])-int(lut[64]) > 64


def test_camera_sequence_checkpoint_and_proxy_are_independent(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCKFRAME_CACHE_DIR", str(tmp_path/"cache"))
    cancel = Event()
    path = camera_check.fixture(tmp_path,"log","60000/1001","pcm_s16le","640:360")
    info = media.import_video(str(path), cancel)
    assert info.canon_log3 and info.color_range == "pc"
    pixels = Path(info.proxy).read_bytes()
    anchors = {5: camera_check.demo_frame(5)[1]}
    kwargs = dict(segmented_tracking=True, segment_frames=10, tracking_guard=True)
    result = track_video(info,anchors,0,11,cancel,**kwargs)
    assert result.performance["camera_input"] == "log-contrast-v1"
    again = track_video(info,anchors,0,11,cancel,**kwargs)
    assert again.performance["resumed_frames"] > 0
    np.testing.assert_array_equal(again.boxes, result.boxes)
    other = replace(info, camera_model="",canon_log3=False,color_transfer="bt709")
    changed = track_video(other, anchors,0,11,cancel,previous=result,**kwargs)
    assert changed.performance["resumed_frames"] == 0 and changed.performance["reused_frames"] == 0
    assert Path(info.proxy).read_bytes() == pixels
    target = tmp_path/"项目.locksequence"
    save_sequence(target,[Clip(info,Settings(tracking_guard=True),anchors,0,11,result)])
    restored = read_sequence(target)[0]
    assert restored.info.camera_model == "Canon EOS R8" and restored.info.canon_log3
    np.testing.assert_array_equal(restored.track.positions,result.positions)


def test_reject_silent_chroma_loss(monkeypatch):
    info = VideoInfo("clip.mp4",640,360,30,1,pixel_format="yuv422p10le",bit_depth=10)
    actual = dict(nb_frames=30,width=640,height=360,duration=1,pix_fmt="yuv420p10le")
    monkeypatch.setattr(retime_renderer,"probe_native",lambda *_:actual)
    with pytest.raises(ValueError,match="4:2:2"):
        retime_renderer._validate_product(None,info,{},dict(width=640,height=360,bit_depth=10,
            hdr=False,pixel_format=info.pixel_format,color_mode="source"),30,Event())


def test_camera_real_codecs_synthetic_tracking_and_batch(tmp_path,monkeypatch):
    monkeypatch.setenv("LOCKFRAME_CACHE_DIR", str(tmp_path/"cache"))
    cases = camera_check.check(tmp_path)
    assert cases["pq"]["transfer"] == hdr_color.PQ
    assert not cases["slow"]["audio"] and cases["log"]["audio"]
    assert cases["log"]["precision_checked"] and cases["log"]["encoder"]=="libx265"
