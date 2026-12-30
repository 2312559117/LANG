"""Offline camera-format regression using the bundled synthetic target. No camera data."""
from pathlib import Path
from threading import Event
from fractions import Fraction
import json
import tempfile
import traceback

import numpy as np

from . import __version__, media
from .models import Settings
from .demo import demo_frame
from .retime_frames import probe_native, run_process
from .tracking import track_video
from .sequence import Clip, clip_thumbnail
from .original_preview import read_original_frames
from .batch_export import prepare_exports, run_exports


def fixture(folder, name, rate, audio, size):
    """Simulate sampling, tags, framing and audio only, never a sensor or a Canon LUT."""
    target = folder / (name + '.MP4')
    video = ['-metadata', 'model=Canon EOS R8', '-movflags', 'use_metadata_tags']
    vf = f'setpts=N*({rate})^(-1)/TB,scale={size}'
    if name in ('log', 'pq'):
        pq = name == 'pq'
        tags = ('colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc'
                if pq else 'colorprim=bt709:colormatrix=bt709:range=full')
        if not pq:
            vf += ':out_range=full,eq=contrast=0.55'
            video.extend(['-metadata', 'gamma=Canon Log 3', '-color_range', 'pc'])
        video.extend(['-pix_fmt', 'yuv422p10le', '-c:v', 'libx265', '-preset', 'ultrafast',
                      '-x265-params', 'pools=2:frame-threads=2:cll=0:' + tags, '-tag:v', 'hvc1'])
    else:
        video.extend(['-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-preset', 'veryfast'])
    # Force a new time base to retain distinct frames when simulating 59.94.
    vf = 'settb=1/60000,' + vf
    sound = ['-af', 'atrim=duration=0.6', '-ar', '48000', '-c:a', audio] if audio else ['-an']
    run_process([media.find_tool('ffmpeg'), '-v', 'error', '-nostdin', '-n', '-i',
                 str(media.resource_root() / 'assets/demo.mp4'), '-vf', vf + ',fps=' + rate,
                 '-frames:v', '12', *video, *sound, str(target)], Event())
    return target


def check(directory, *, full=False):
    cancel, clips, facts = Event(), [], {}
    for name, rate, audio in [('standard', '60000/1001', 'aac'), ('log', '60000/1001', 'pcm_s16le'),
                              ('pq', '50', 'aac'), ('slow', '30000/1001', None)]:
        size = ('1920:1080' if name == 'slow' else '3840:2160') if full else '640:360'
        path = fixture(directory, name, rate, audio, size)
        info = media.import_video(str(path), cancel)
        assert info.camera_model == 'Canon EOS R8' and info.canon_log3 == (name == 'log')
        assert info.frames == 12 and abs(info.fps - float(Fraction(rate))) < .001, info
        assert info.has_audio == bool(audio) and info.hdr == (name == 'pq'), info
        assert info.bit_depth == (10 if name in ('log', 'pq') else 8)
        assert clip_thumbnail(Clip(info))
        assert read_original_frames(info, (5,), cancel)[5].shape[:2] == (info.height, info.width)
        anchors = {5: demo_frame(5)[1]}
        result = track_video(info, anchors, 0, 11, cancel, tracking_guard=True, pause_on_lost=True)
        result.validate(info.frames)
        assert not result.lost_frames
        if name in ('log', 'pq'):
            assert result.performance['motion_input'] == 'proxy'
        if name == 'log':
            tr = track_video(info, anchors, 0, 11, cancel, mode='precision', pause_on_lost=True)
            tr.validate(info.frames)
            assert not tr.lost_frames and tr.performance['camera_input'] == 'log-contrast-v1'
        truth = np.array([demo_frame(i)[1][:2] for i in range(12)]) + np.array(anchors[5][2:]) / 2
        error = np.linalg.norm((result.positions - truth) * [960, 540], axis=1)
        assert error.max() < 3, (name, error)
        clips.append(Clip(info, Settings(acceleration='cpu', resolution=0, tracking_guard=True),
                          anchors, 0, 11, result))
        facts[name] = dict(size=size, fps=info.fps, input=info.pixel_format, audio_input=audio,
                           max_error_at_960px=float(error.max()), precision_checked=name == 'log')
    jobs = prepare_exports(clips, directory / '成片')
    outcomes = run_exports(jobs, cancel)
    assert len(outcomes) == len(clips)
    for name, clip, outcome in zip(facts, clips, outcomes):
        assert outcome['state'] == '完成', (name, outcome['detail'])
        product = media.probe(outcome['destination'])
        stream = probe_native(outcome['destination'], cancel)
        assert int(stream['nb_frames']) == 12 and product.has_audio == clip.info.has_audio
        assert abs(product.duration - 12 / clip.info.fps) <= 1 / clip.info.fps
        assert abs(product.fps - clip.info.fps) < .01
        assert product.pixel_format == clip.info.pixel_format and product.hdr == clip.info.hdr
        assert (product.width, product.height) == (clip.info.width, clip.info.height)
        facts[name].update(output=product.pixel_format, frames=12, audio=product.has_audio,
                           transfer=product.color_transfer, encoder=outcome['result']['encoder'])
    return facts


def run(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    report = dict(version=__version__, ok=False, synthetic=True)
    try:
        with tempfile.TemporaryDirectory(dir=folder) as root:
            report['checks'] = check(Path(root))
        report['ok'] = True
    except Exception:
        report['error'] = traceback.format_exc()
    (folder/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    return 0 if report['ok'] else 1
