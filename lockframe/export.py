from __future__ import annotations
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
import subprocess
from .video_pipe import open_raw_process
import tempfile
import threading
import time
import cv2
import numpy as np
from .media import NO_WINDOW, check_cancel, find_tool, run_ffmpeg
from .models import Settings, TrackResult, VideoInfo, file_fingerprint
from .stabilization import build_plan
from .encoding import encoder_options, select_encoder, HardwareEncodingError
from .logging import get_logger
from .regions import shape_matches, guard_matches
from .retime_frames import cancel_guard

log = get_logger("export")


def _read_frames(stream, info, track, cancel, reader):
    """Borrow the current buffer until the next iteration. Only one read may be in flight."""
    shape = (info.height, info.width, 3)
    current = np.empty(shape, dtype=np.uint8)
    spare = np.empty_like(current) if track.count > 1 and current.nbytes <= 32 * 1024**2 else None
    pending = None
    for absolute in range(track.start, track.end + 1):
        check_cancel(cancel)
        count = stream.readinto(current) if pending is None else pending.result()
        check_cancel(cancel)
        if count != current.nbytes:
            raise RuntimeError(f"原视频在第 {absolute + 1} 帧解码中断")
        if spare is not None and absolute < track.end:
            pending = reader.submit(stream.readinto, spare)
        yield absolute, current
        if spare is not None:
            current, spare = spare, current


@contextmanager
def _source_frames(info, track, folder, cancel):
    """Stream each selected original frame once on the existing CFR clock."""
    vf = (f"fps={info.fps:.10f},trim=start_frame={track.start}:end_frame={track.end + 1},"
          f"setpts=PTS-STARTPTS,scale={info.width}:{info.height},setsar=1")
    with (folder / "decode.log").open("wb") as errors:
        decoder = open_raw_process([
            find_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin",
            "-i", info.path, "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", vf,
            "-frames:v", str(track.count), "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ], stdout=subprocess.PIPE, stderr=errors, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
        reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="export-read")
        try:
            with cancel_guard(decoder, cancel):
                yield _read_frames(decoder.stdout, info, track, cancel, reader)
            check_cancel(cancel)
            decoder.stdout.close()
            while decoder.poll() is None:
                check_cancel(cancel)
                cancel.wait(.1)
            if decoder.returncode:
                raise RuntimeError("原视频解码失败，请检查原视频和磁盘空间")
        finally:
            if decoder.poll() is None: decoder.kill()
            decoder.wait()
            reader.shutdown()
            decoder.stdout.close()


def export_video(info: VideoInfo, track: TrackResult, settings: Settings,
                 destination: str, cancel: threading.Event, progress=None, *, overwrite=True) -> dict:
    if track is None or not track.performance.get("complete", True):
        raise ValueError("跟踪尚未完成，请修正并继续跟踪后导出")
    settings.validate()
    if not guard_matches(track, settings):
        raise ValueError("增强防漂移设置已改变，请重新跟踪")
    if not shape_matches(track, settings):
        raise ValueError("区域形状或顶点已修改，结果已过期，请重新跟踪")
    if settings.output_color != 'source' or settings.retime.get('enabled') or getattr(info,'hdr',False) or getattr(info,'bit_depth',8) > 8:
        from .time_remap_map import output_frame_map
        from .retime_renderer import render_retimed_video
        mapping=output_frame_map(settings.retime or None,track.count)
        return render_retimed_video(info,track,settings,mapping,destination,cancel,progress,overwrite=overwrite)
    log.info("开始导出 帧=%s 分辨率=%d 设备=%s 目标=%s",
             f"{track.start}..{track.end}" if track is not None else "-",
             settings.resolution, settings.acceleration,
             Path(destination).name)
    encoder = select_encoder(settings.acceleration, cancel)
    try:
        return _export_video(info, track, settings, destination, cancel, progress, encoder, overwrite=overwrite)
    except HardwareEncodingError:
        if encoder == "libx264":
            raise
        if progress:
            progress(0., "硬件编码不可用，正在改用 CPU 重新渲染")
        result = _export_video(info, track, settings, destination, cancel, progress, "libx264", overwrite=overwrite)
        result["hardware_fallback"] = True
        return result

def _export_video(info, track, settings, destination, cancel, progress, encoder_name, overwrite=True):
    check_cancel(cancel)
    started = time.perf_counter()
    plan = build_plan(info, track, settings)  # Includes full track validation.
    if track.lost_frames:
        raise ValueError(f"有 {len(track.lost_frames)} 帧跟丢。请补关键帧并重新跟踪后导出。")
    target = Path(destination).resolve()
    if not overwrite and target.exists():
        raise FileExistsError("输出文件已存在，重新入队将自动编号")
    if target == Path(info.path).resolve() or target == Path(info.proxy).resolve():
        raise ValueError("输出文件不能覆盖原视频或分析预览")
    if target.suffix.lower() != ".mp4":
        raise ValueError("请导出为 .mp4 文件")
    if file_fingerprint(info.path) != info.fingerprint:
        raise ValueError("原视频已经被修改，请重新导入并跟踪")
    duration = track.count / info.fps
    ffmpeg = find_tool("ffmpeg")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".lockframe-export-", dir=target.parent) as directory:
        folder = Path(directory)
        silent, finished = folder / "video.mp4", folder / "finished.mp4"
        with (folder / "encode.log").open("wb") as encode_log:
            encoder = None
            try:
                with _source_frames(info, track, folder, cancel) as frames:
                    encoder = open_raw_process([
                        ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                        "-pix_fmt", "bgr24", "-s", f"{plan.width}x{plan.height}", "-r", f"{info.fps:.10f}",
                        "-i", "pipe:0", "-an", *encoder_options(encoder_name, settings.crf),
                        "-pix_fmt", "yuv420p", *([] if info.has_audio else ["-movflags", "+faststart"]), str(silent),
                    ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=encode_log, creationflags=NO_WINDOW)
                    output = np.empty((plan.height, plan.width, 3), dtype=np.uint8)
                    with cancel_guard(encoder, cancel):
                        for index, (absolute, frame) in enumerate(frames):
                            check_cancel(cancel)
                            result = cv2.warpAffine(frame, plan.matrices[absolute - track.start],
                                (plan.width, plan.height), dst=output, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                            try:
                                if encoder.stdin.write(memoryview(result).cast("B")) != result.nbytes:
                                    raise OSError("视频编码管道写入不完整")
                            except OSError as error:
                                check_cancel(cancel)
                                raise HardwareEncodingError("编码器异常退出，请检查磁盘空间和输出路径") from error
                            if progress and (index % 4 == 0 or index == track.count - 1):
                                progress(.9 * (index + 1) / track.count, f"正在从原片顺序渲染 · {encoder_name}")
                try: encoder.stdin.close()
                except OSError as error:
                    check_cancel(cancel)
                    raise HardwareEncodingError("视频编码器提前退出") from error
                while encoder.poll() is None:
                    check_cancel(cancel)
                    cancel.wait(.1)
                if encoder.returncode: raise HardwareEncodingError("视频编码失败")
            finally:
                if encoder is not None:
                    if encoder.poll() is None: encoder.kill()
                    encoder.wait()
                    if encoder.stdin and not encoder.stdin.closed:
                        try: encoder.stdin.close()
                        except OSError: pass
        check_cancel(cancel)
        encoded = time.perf_counter()
        if info.has_audio:
            run_ffmpeg([
                "-ss", f"{track.start / info.fps:.10f}", "-t", f"{duration:.10f}",
                "-i", info.path, "-i", str(silent),
                "-map", "1:v:0", "-map", "0:a:0?", "-c:v", "copy", "-c:a", "aac",
                "-b:a", "192k", "-af", "apad", "-t", f"{duration:.10f}",
                "-map_metadata", "-1", "-movflags", "+faststart", str(finished),
            ], cancel, duration,
                (lambda value: progress(.9 + .09 * value, "正在保留原片声音")) if progress else None)
        else: silent.replace(finished)
        check_cancel(cancel)
        from .retime_renderer import _validate_product
        _validate_product(finished, info, {}, dict(width=plan.width, height=plan.height,
                                                  bit_depth=8, hdr=False), track.count, cancel)
        check_cancel(cancel)
        if file_fingerprint(info.path) != info.fingerprint:
            raise ValueError("原视频在导出期间已被修改，未保存成品")
        if overwrite: os.replace(finished, target)
        elif os.name == "nt": os.rename(finished, target)
        else: os.link(finished, target)
    if progress: progress(1., "导出完成")
    log.info("导出完成 编码=%s 尺寸=%dx%d 帧=%d 文件=%s 视频耗时=%.3fs 封装耗时=%.3fs",
             encoder_name, plan.width, plan.height, track.count, target.name,
             encoded - started, time.perf_counter() - encoded)
    return dict(path=str(target),width=plan.width,height=plan.height,frames=track.count,
                zoom=plan.zoom,limited_frames=plan.limited_frames,encoder=encoder_name,
                duration=duration,audio_policy="original" if info.has_audio else "none")
