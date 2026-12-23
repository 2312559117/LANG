"""Generated, tagged media; these checks do not use camera files."""
from pathlib import Path
from dataclasses import replace
import hashlib
import threading

import numpy as np
import pytest

from lockframe import retime_renderer
from lockframe.batch_export import prepare_exports, run_exports
from lockframe.encoding import HardwareEncodingError, select_hevc
from lockframe.export import export_video
from lockframe.hdr_check import apple_like_clip, still_track
from lockframe.hdr_color import (HLG, PQ, badge, clip_color, color_plan, compatible_layer,
                                 compatibility_note, linear_input)
from lockframe.hdr_view import FrameStream
from lockframe.media import Cancelled, find_tool, import_video, inspect_video, probe
from lockframe.models import Settings, VideoInfo
from lockframe.retime_frames import run_process
from lockframe.sequence import Clip, clip_thumbnail, read_sequence, save_sequence
from lockframe.stabilization import build_plan


def record(profile=8, ident=4, **other):
    return dict(side_data_type='DOVI configuration record',dv_profile=profile,
                dv_bl_signal_compatibility_id=ident, **other)


@pytest.mark.parametrize('compat,trc', [(4,HLG),(1,PQ)])
def test_verified_dv_tag_inference_and_rpu(compat,trc):
    raw = dict(side_data_list=[record(ident=compat),dict(side_data_type='DOVI RPU Data')])
    classified = compatible_layer(raw)
    assert classified['color_transfer']==trc and classified['color_primaries']=='bt2020'
    assert classified['color_space']=='bt2020nc' and classified['dynamic_hdr']==f'Dolby Vision 8.{compat}'
    assert 'color_transfer' not in raw


@pytest.mark.parametrize('side', [record(5,0),record(8,0),record(8,2),record(el_present_flag=1),
                                  record(bl_present_flag=0),dict(side_data_type='DOVI RPU Data')])
def test_unknown_layers_fail_closed(side):
    with pytest.raises(ValueError,match='杜比视界'):
        compatible_layer(dict(side_data_list=[side]))


def test_conflicting_dv_and_hdr10plus():
    with pytest.raises(ValueError,match='冲突'):
        compatible_layer(dict(color_transfer=PQ,side_data_list=[record()]))
    plus = [dict(side_data_type='HDR Dynamic Metadata SMPTE2094-40 (HDR10+)')]
    assert compatible_layer(dict(color_transfer=PQ,side_data_list=plus))['dynamic_hdr']=='HDR10+'
    with pytest.raises(ValueError,match='HDR10'):
        compatible_layer(dict(color_transfer=HLG,side_data_list=plus))


def test_old_project_and_bad_mode():
    assert Settings.from_dict({}).output_color=='source'
    with pytest.raises(ValueError,match='输出色彩'):
        Settings(output_color='invalid').validate()
    assert badge(VideoInfo('sample.mov',64,64,30,2,bit_depth=10))=='SDR'


@pytest.fixture(scope='module')
def source(tmp_path_factory):
    return apple_like_clip(tmp_path_factory.mktemp('apple'))


@pytest.fixture
def clip(source, tmp_path, monkeypatch):
    monkeypatch.setenv('LOCKFRAME_CACHE_DIR',str(tmp_path/'cache'))
    monkeypatch.setenv('LOCKFRAME_RETIME_TEMP',str(tmp_path/'temp'))
    info=import_video(str(source),threading.Event())
    track=still_track(info)
    return Clip(info, Settings(acceleration='cpu',resolution=0),track.anchors,0,11,track=track)


def test_import_rotated_base_layer_and_thumbnail(clip):
    info=clip.info
    assert info.hdr and info.bit_depth==10 and info.has_audio
    assert (info.width,info.height,info.frames)==(180,320,12)
    assert badge(info)=='DV 8.4' and 'BT.2020' in clip_color(info)
    assert 'HLG' in compatibility_note(info,'source')
    assert probe(info.proxy).color_transfer=='bt709'
    lazy=inspect_video(info.path,threading.Event())
    assert not lazy.proxy and clip_thumbnail(replace(clip,info=lazy)).startswith(b'\xff\xd8')


def test_batch_snapshot_and_transforms(clip,tmp_path):
    src=clip.info.path
    before=hashlib.sha256(Path(src).read_bytes()).digest()
    clips=[replace(clip,settings=replace(clip.settings,output_color=m),id=m)
           for m in ('source','hlg','hdr10','sdr')]
    path=str(tmp_path/'queue.locksequence')
    save_sequence(path,clips)
    loaded=read_sequence(path)
    assert [c.settings.output_color for c in loaded]==['source','hlg','hdr10','sdr']
    tasks=prepare_exports(loaded,tmp_path)
    for c in loaded:
        c.settings.output_color='sdr'
    outcomes=run_exports(tasks,threading.Event())
    for task,row,trc in zip(tasks,outcomes,[HLG,HLG,PQ,'bt709']):
        assert row['state']=='完成',row['detail']
        assert '动态元数据' in row['detail']
        info=probe(task.destination)
        assert info.color_transfer==trc and info.bit_depth==(8 if trc=='bt709' else 10)
        assert (info.width,info.height,info.has_audio)==(180,320,True)
        assert not info.dynamic_hdr and not info.content_light
        assert abs(info.duration-.5)<.01 and row['result']['frames']==12
    assert hashlib.sha256(Path(src).read_bytes()).digest()==before


def test_hardware_failure_rewinds_in_10bit(clip,tmp_path,monkeypatch):
    monkeypatch.setattr(retime_renderer,'select_hevc',lambda *_:'hevc_qsv')
    attempt=retime_renderer._render_attempt
    calls=[]
    def fail_first(*args):
        calls.append(args[-2])
        if len(calls)==1:
            args[4].read(4)
            raise HardwareEncodingError('device unavailable')
        return attempt(*args)
    monkeypatch.setattr(retime_renderer,'_render_attempt',fail_first)
    output=str(tmp_path/'重试.mp4')
    result=export_video(clip.info,clip.track,replace(clip.settings,acceleration='auto',output_color='hdr10'),
                        output,threading.Event())
    assert calls==['hevc_qsv','libx265'] and result['hardware_fallback']
    assert probe(output).color_transfer==PQ and probe(output).bit_depth==10


def test_preserve_chroma_and_cancel():
    c=threading.Event()
    assert select_hevc('auto',c,'yuv422p10le')=='libx265'
    assert select_hevc('auto',c,'yuv420p12le')=='libx265'
    c.set()
    with pytest.raises(Cancelled):
        select_hevc('auto',c,'yuv420p10le')


def test_source_sdr_and_hdr_are_converted_not_relabelled(clip):
    info=clip.info
    for mode in ('hdr10','sdr'):
        plan=color_plan(info,mode,info.pixel_format)
        assert 'zscale' in plan.filters and 'linear' in plan.filters
        assert ('tonemap' in plan.filters)==(mode=='sdr')
        assert not plan.output.content_light and not plan.output.dynamic_hdr
    assert color_plan(info,'source',info.pixel_format).filters==''


@pytest.mark.parametrize('trc,code,nits',[(PQ,509,100.),(PQ,723,1000.),(HLG,721,203.),(HLG,940,1000.)])
def test_known_linear_luminance_for_windows_scrgb(trc,code,nits):
    info=VideoInfo('neutral',64,64,24,1,hdr=True,bit_depth=10,color_range='tv',
                   color_transfer=trc,color_primaries='bt2020',color_space='bt2020nc')
    vf=linear_input(info,80,display_size=(64,64))
    pixels=run_process([find_tool('ffmpeg'),'-v','error','-f','lavfi','-i',
        f'nullsrc=s=64x64,format=yuv420p10le,geq=lum={code}:cb=512:cr=512',
        '-frames:v','1','-vf',vf,'-pix_fmt','gbrpf32le','-f','rawvideo','pipe:1'],threading.Event())
    measured=np.frombuffer(pixels,'<f4').mean()*80
    assert measured==pytest.approx(nits,rel=.015)


def test_preview_hdr_and_sdr_seek_and_construction(clip):
    info=clip.info
    plan=build_plan(info,clip.track,replace(clip.settings,target_x=.35))
    for native in (True,False):
        reader=FrameStream(info,native)
        try:
            for index in (0,1,7,4):
                a,b=reader.pair(index,plan,0,[(240,300),(240,300)])
                assert a.shape==b.shape==(300,240,4 if native else 3)
                assert a.dtype==(np.float16 if native else np.uint8)
                assert np.isfinite(a).all() and not np.array_equal(a,b)
                if native:
                    assert a[:,:,:3].max()>1
            reader.interrupt()
            with pytest.raises(ValueError):
                reader.read(1)
        finally:
            reader.close()
    assert reader.proc is None
