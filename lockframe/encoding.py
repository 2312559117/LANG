"""Probe working hardware encoders, not just advertised build capabilities."""
import subprocess

from .media import NO_WINDOW, check_cancel, find_tool

_verified = {}


def encoder_options(name, quality):
    if name == "h264_nvenc":
        return ["-c:v", name, "-preset", "p5", "-rc", "vbr", "-cq", str(quality), "-b:v", "0"]
    if name == "h264_amf":
        return ["-c:v", name, "-quality", "quality", "-rc", "cqp", "-qp_i", str(quality), "-qp_p", str(quality)]
    if name == "h264_qsv":
        return ["-c:v", name, "-preset", "medium", "-global_quality", str(quality)]
    return ["-c:v", "libx264", "-crf", str(quality), "-preset", "fast"]


def select_encoder(acceleration, cancel):
    check_cancel(cancel)
    if acceleration == "cpu":
        return "libx264"
    ffmpeg = find_tool("ffmpeg")
    if ffmpeg in _verified:
        return _verified[ffmpeg]
    for name in ("h264_nvenc", "h264_amf", "h264_qsv"):
        check_cancel(cancel)
        try:
            result = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                                     "-f", "lavfi", "-i", "color=c=black:s=640x360:r=30:d=0.1",
                                     "-frames:v", "1", *encoder_options(name, 18),
                                     "-pix_fmt", "yuv420p", "-f", "null", "-"],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    timeout=4, creationflags=NO_WINDOW)
            check_cancel(cancel)
            if result.returncode == 0:
                _verified[ffmpeg] = name
                return name
        except (OSError, subprocess.TimeoutExpired):
            continue
    _verified[ffmpeg] = "libx264"
    return "libx264"


class HardwareEncodingError(RuntimeError):
    pass


def hevc_options(name, quality):
    common = ['-c:v', name, '-profile:v', 'main10', '-tag:v', 'hvc1']
    if name == 'hevc_nvenc':
        return common + ['-preset', 'p5', '-rc', 'vbr', '-cq', str(quality), '-b:v', '0']
    if name == 'hevc_qsv':
        return common + ['-preset', 'medium', '-global_quality', str(quality)]
    if name == 'hevc_amf':
        return common + ['-quality', 'quality', '-rc', 'cqp', '-qp_i', str(quality), '-qp_p', str(quality)]
    raise ValueError('未知硬件 HEVC 编码器')


def select_hevc(acceleration, cancel, pixel_format):
    """Require an actual 10-bit encode. Do not subsample 4:2:2/4:4:4 for acceleration."""
    check_cancel(cancel)
    if acceleration == 'cpu' or pixel_format != 'yuv420p10le':
        return 'libx265'
    ffmpeg = find_tool('ffmpeg')
    key = (ffmpeg, 'hevc-main10')
    if key in _verified:
        return _verified[key]
    for name in ('hevc_nvenc', 'hevc_amf', 'hevc_qsv'):
        check_cancel(cancel)
        try:
            result = subprocess.run([ffmpeg, '-v','error','-nostdin','-f','lavfi','-i',
                                     'color=s=640x360:d=0.12,format=p010le', '-frames:v','2',
                                     *hevc_options(name, 18), '-pix_fmt','p010le','-f','null','-'],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    timeout=6, creationflags=NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired):
            continue
        check_cancel(cancel)
        if result.returncode == 0:
            _verified[key] = name
            return name
    _verified[key] = 'libx265'
    return 'libx265'
