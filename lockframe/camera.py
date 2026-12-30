"""Conservative camera hints. The decoded stream, not the filename, determines the pipeline."""
from __future__ import annotations

import re
from pathlib import Path

from .hdr_color import HLG, PQ, MISSING

_MODEL = re.compile(r"(?:Canon\s+)?EOS[\s-]*R8", re.I)
_EMBEDDED = re.compile(rb"(?<![A-Za-z0-9])Canon EOS R8(?:\x00|$)", re.I)
_LOG = re.compile(r"(?:canon|c)[\s_-]*log[\s_-]*3", re.I)
_MODEL_TAGS = {"model", "camera_model", "camera_model_name", "com.apple.quicktime.model",
               "com.canon.camera.model", "©mod"}
_LOG_TAGS = {"gamma", "gamma_curve", "picture_profile", "color_profile", "canon_log",
             "com.canon.gamma", "com.apple.quicktime.camera.gamma"}


def _embedded_r8(path):
    """Bounded ISO BMFF metadata walk. Skip mdat, never scan movie pixels or file names."""
    if Path(path).suffix.lower() not in (".mp4", ".mov"):
        return False
    budget, atoms = 256 * 1024, 256
    with Path(path).open("rb") as stream:
        def contains(start, end, depth):
            nonlocal budget, atoms
            while start + 8 <= end and atoms and budget > 0:
                atoms -= 1
                stream.seek(start)
                head = stream.read(8)
                if len(head) != 8:
                    return False
                length = int.from_bytes(head[:4], "big")
                kind = head[4:]
                offset = start + 8
                if length == 1:
                    length = int.from_bytes(stream.read(8), "big")
                    offset += 8
                stop = start + length if length else end
                if stop < offset or stop > end:
                    return False
                if kind in (b"moov", b"udta") and depth < 3:
                    if contains(offset, stop, depth + 1):
                        return True
                elif kind in (b"CNTH", b"CNDA", b"\xa9mod", b"uuid"):
                    size = min(budget, stop - offset)
                    budget -= size
                    data = stream.read(size)
                    if kind == b"CNTH" and data[4:8] == b"CNDA":
                        data = data[8:]
                    if _EMBEDDED.search(data):
                        return True
                start = stop
            return False
        return contains(0, stream.seek(0, 2), 0)


def camera_metadata(path, container, video):
    tags = {}
    for source in (container, video):
        for k, v in (source.get("tags") or {}).items():
            tags[k.casefold()] = str(v).strip(" \0")
    r8 = any(_MODEL.fullmatch(tags.get(k, "")) for k in _MODEL_TAGS)
    if not r8 and video.get("codec_name") in ("h264", "hevc") and not any(tags.get(k) for k in _MODEL_TAGS):
        try:
            r8 = _embedded_r8(path)
        except OSError:
            pass  # Metadata hints are optional, including on remote volumes.
    log3 = (video.get("color_transfer") not in (PQ, HLG) and
            any(_LOG.fullmatch(tags.get(k, "")) for k in _LOG_TAGS))
    return dict(camera_model="Canon EOS R8" if r8 else "", canon_log3=log3)


def high_422(info):
    return getattr(info, "bit_depth", 8) >= 10 and getattr(info, "pixel_format", "") in (
        "yuv422p10le", "p210le", "yuv422p12le", "yuv422p16le", "p216le")


def analysis_profile(info):
    """Independent from display grading. Never infer a Log encoding solely from bit depth."""
    if getattr(info, "canon_log3", False) and not info.hdr:
        return "log-contrast-v1"
    if not high_422(info):
        return ""
    if not info.hdr and (getattr(info, "camera_model", "") == "Canon EOS R8"
                         or info.color_transfer in MISSING):
        return "flat-422-v1"
    return "native-422-proxy-v1"


def contrast_lut():
    # A fixed, monotone luminance curve. Do not estimate contrast anew on every frame
    # (which changes the reference when the background or exposure changes).
    import numpy as np
    return np.rint(np.interp(np.arange(256), [0, 48, 160, 255], [0, 32, 186, 255])).astype(np.uint8)
