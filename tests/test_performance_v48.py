"""Contracts for cached previews, recovery, expensive UI actions and native export."""
from copy import deepcopy
from dataclasses import replace
import errno
import io
import os
from pathlib import Path
from threading import Event
from uuid import uuid4

import numpy as np
import pytest

from lockframe import media, sequence, workspace_autosave as autosave
from lockframe.flow.frame import parse_format, YuvFrame
from lockframe.models import file_fingerprint
from lockframe.retime_renderer import _commit, _WarpBuffers, _write_native_frame, transform_frame
from lockframe.retime_store import StreamingFrameStore
from lockframe.v072_check import activate
from test_retime_integration import contract_clip
from test_workflow_v9 import window, source


def test_cached_metadata_is_private_invalidated_and_cancellable(contract_clip, monkeypatch):
    info = contract_clip.info
    path = Path(info.path)
    calls = []
    def probe(name, cancel):
        calls.append(name)
        return replace(info, fingerprint=file_fingerprint(name), proxy="")
    monkeypatch.setattr(media, "probe", probe)
    cancel = Event()
    first = media.inspect_video(info.path, cancel)
    first.fps, first.proxy = 60, "other.mp4"
    again = media.inspect_video(info.path, cancel)
    assert (again.fps, again.proxy) == (info.fps, "") and len(calls) == 1
    cancel.set()
    with pytest.raises(media.Cancelled):
        media.inspect_video(info.path, cancel)
    path.write_bytes(b"new data in the same path")
    new = media.inspect_video(info.path, Event())
    assert new.fingerprint != first.fingerprint and len(calls) == 2


def test_broken_proxy_is_repaired_on_reopen_not_confused_with_original(source, tmp_path, monkeypatch):
    monkeypatch.setattr(media, "cache_root", lambda: tmp_path)
    path = Path(source.info.path)
    original = file_fingerprint(str(path))
    opened = media.import_video(str(path), Event())
    proxy = Path(opened.proxy)
    proxy.write_bytes(b"broken")
    repaired = media.import_video(str(path), Event())
    assert repaired.frames == opened.frames and proxy.stat().st_size > 100
    assert not list(tmp_path.glob("*.partial.mp4"))
    monkeypatch.setattr(media.cv2, "VideoCapture", lambda *_: pytest.fail("reopened verified proxy"))
    assert media.import_video(str(path), Event()).frames == opened.frames
    assert original == file_fingerprint(str(path))


def test_preview_cache_does_not_move_decoder_or_alias_image(source):
    cache = media.PreviewFrameCache(limit=2)
    path = source.info.proxy
    def open_reader():
        return media.FrameReader(path, interactive=True, preview_cache=cache)
    reader = open_reader()
    try:
        target = reader.read(12)
        expected = target.copy()
        target.fill(0)
    finally:
        reader.close()
    reader = open_reader()
    plain = media.FrameReader(path)
    try:
        assert reader.capture is None
        np.testing.assert_array_equal(expected, reader.read(12))
        assert reader.capture is None
        reader.read(0)
        hit = reader.read(12)
        assert cache.hits == 2 and reader.next_frame == 1
        np.testing.assert_array_equal(expected, hit)
        hit.fill(1)
        np.testing.assert_array_equal(expected, reader.read(12))
        np.testing.assert_array_equal(plain.read(1), reader.read(1))
        np.testing.assert_array_equal(plain.read(2), reader.read(2))
        assert len(cache.frames) == 2 and cache.size == expected.nbytes * 2
        cache.clear()
        assert cache.size == 0 and not cache.frames
    finally:
        reader.close()
        plain.close()


def test_playback_keeps_parked_clips_in_the_bounded_preview_cache(source):
    cache = media.PreviewFrameCache(limit=2)
    parked = np.array([12], dtype=np.uint8)
    cache.store(("elsewhere", 5), parked)
    reader = media.FrameReader(source.info.proxy, interactive=True, preview_cache=cache)
    try:
        reader.set_playback(True, 0)
        for index in range(10):
            last = reader.read(index)
        assert len(cache.frames) == 1
        reader.set_playback(False, index)
        assert cache.lookup(("elsewhere", 5)) is parked
        np.testing.assert_array_equal(cache.lookup((reader._stamp, index)), last)
    finally:
        reader.close()


def test_only_active_rows_are_touched_and_selection_is_preserved(window, source, monkeypatch):
    clips = [deepcopy(source) for _ in range(12)]
    for clip in clips:
        clip.id = uuid4().hex
    activate(window, clips)
    selected = set(window._selected_clip_ids())
    calls = []
    refresh = window._refresh_clip_row
    def count(clip_id):
        calls.append(clip_id)
        refresh(clip_id)
    monkeypatch.setattr(window, "_refresh_clip_row", count)
    monkeypatch.setattr(window, "_refresh_sequence", lambda *_: pytest.fail("rebuilt the library"))
    window._set_composition(.51, .49)
    window._sync_ui()
    assert set(calls) == {clips[0].id}
    assert set(window._selected_clip_ids()) == selected
    assert clips[1].settings != window.settings()


def test_failed_seek_does_not_relabel_picture_or_move_correction(window, source, monkeypatch):
    activate(window, [deepcopy(source)])
    window._seek(7)
    frame = window.frame
    def failed(index):
        raise ValueError("decode interrupted")
    monkeypatch.setattr(window.reader, "read", failed)
    window._seek(12)
    assert window.frame_index == window.timeline.value() == 7 and window.frame is frame
    assert "decode interrupted" in window.status_label.text()


def test_scrub_collapses_intermediate_seeks_and_never_delivers_to_next_clip(window):
    bar = window.strip
    received = []
    bar.seek.connect(received.append)
    bar.load_state({}, 100, 30)
    bar._drag = ("seek",)
    for frame in range(3, 52):
        bar._queue_drag_seek(frame)
    assert received == [3]
    bar.mouseReleaseEvent(None)
    assert received == [3, 51] and not bar._drag_seek_timer.isActive()
    bar._drag = ("seek",)
    bar._queue_drag_seek(6)
    bar._queue_drag_seek(11)
    bar.load_state({}, 30, 25)
    bar._deliver_drag_seek()
    assert received == [3, 51, 6] and not bar._drag_seek_timer.isActive()


def test_view_only_rotates_verified_generations_and_repairs_corruption(contract_clip, tmp_path):
    folder = tmp_path / "recovery"
    def save(i):
        return autosave.write_workspace([contract_clip], {"selection": i}, folder, Event())
    first, second = save(0), save(1)
    assert first["file"] != second["file"]
    stamps = {p: p.stat().st_mtime_ns for p in folder.glob("*.locksequence")}
    third = save(2)
    assert third["saved"] and third["bytes_written"] == 0
    assert {p: p.stat().st_mtime_ns for p in folder.glob("*.locksequence")} == stamps
    assert autosave.recover_workspace(folder)[1]["selection"] == 2
    Path(second["file"]).write_bytes(b"damaged")
    fourth = save(3)
    assert fourth["bytes_written"] > 0 and fourth["file"] != first["file"]
    Path(fourth["file"]).write_bytes(b"invalid")
    assert autosave.recover_workspace(folder)[1]["selection"] == 2


def test_manual_save_reuses_unchanged_autosave_but_not_live_writer(contract_clip, tmp_path, window, monkeypatch):
    manager = window._autosave
    autosave.write_workspace([contract_clip], {}, tmp_path / "auto", Event(), track_cache=manager._track_cache)
    expected = sequence.encode_sequence([contract_clip])
    monkeypatch.setattr(autosave, "encode_track_result", lambda *_: pytest.fail("encoded twice"))
    path = tmp_path / "手动.locksequence"
    sequence.save_sequence(path, [contract_clip], encode_track=manager.idle_encoder())
    assert path.read_bytes() == expected
    with monkeypatch.context() as patch:
        patch.setattr(manager, "worker", object())
        assert manager.idle_encoder() is None


def test_cancelled_restore_cannot_commit_a_partial_sequence(contract_clip, monkeypatch):
    cancel = Event()
    monkeypatch.setattr(sequence, "read_sequence", lambda _: [contract_clip])
    def cancel_at_end(clips, cancel, progress):
        cancel.set()
        return clips
    monkeypatch.setattr(sequence, "restore_sequence", cancel_at_end)
    with pytest.raises(media.Cancelled):
        sequence.load_sequence_file("unused", cancel)


@pytest.mark.parametrize("name", ["yuv420p", "yuv420p10le", "yuv444p12le", "p010le", "nv12"])
def test_scratch_pixels_never_leak_and_pipe_is_byte_exact(name):
    fmt = parse_format(name)
    rng = np.random.default_rng(485)
    frame = YuvFrame(tuple(rng.integers(0, 1 << fmt.depth, shape, dtype=fmt.dtype) << fmt.shift
                           for shape in fmt.plane_shapes(64, 48)), fmt)
    original = frame.to_bytes()
    scratch = _WarpBuffers(frame, 48, 32)
    matrix = np.array([[1.1, .02, -2.4], [-.02, 1.05, -.5]])
    expected = transform_frame(frame, matrix, 48, 32).to_bytes()
    result = transform_frame(frame, matrix, 48, 32, buffers=scratch)
    transform_frame(frame, matrix * .7, 48, 32, buffers=scratch)
    assert result.to_bytes() == expected and frame.to_bytes() == original
    stream = io.BytesIO()
    _write_native_frame(stream, result)
    assert stream.getvalue() == expected
    class Short:
        def write(self, chunk):
            return len(chunk) - 1
    with pytest.raises(OSError):
        _write_native_frame(Short(), result)


def test_cached_preview_guard_against_replaced_file(source, tmp_path):
    proxy = tmp_path / "preview.mp4"
    proxy.write_bytes(Path(source.info.proxy).read_bytes())
    cache = media.PreviewFrameCache()
    first = media.FrameReader(str(proxy), interactive=True, preview_cache=cache)
    try:
        first.read(0)
    finally:
        first.close()
    reopened = media.FrameReader(str(proxy), interactive=True, preview_cache=cache)
    try:
        assert reopened.capture is None
        proxy.write_bytes(b"changed before first preview")
        with pytest.raises(ValueError, match="已变更"):
            reopened.read(0)
    finally:
        reopened.close()


def test_cancel_during_snapshot_verification_keeps_previous_generation(contract_clip, tmp_path, monkeypatch):
    folder = tmp_path / "cancel"
    autosave.write_workspace([contract_clip], {}, folder, Event())
    manifest = (folder / "manifest.json").read_bytes()
    cancel = Event()
    original = autosave._verified_generation
    def stop(folder, entry, event):
        event.set()
        return original(folder, entry, event)
    monkeypatch.setattr(autosave, "_verified_generation", stop)
    with pytest.raises(media.Cancelled):
        autosave.write_workspace([contract_clip], {"selection": 2}, folder, cancel)
    assert manifest == (folder / "manifest.json").read_bytes()


def test_stream_prefetch_survives_rewind_without_sharing_mutable_frames(source, tmp_path):
    store = StreamingFrameStore(source.info, source.track, tmp_path, Event(), {"pix_fmt": "yuv420p"})
    try:
        first = store.read_view(0)
        assert not first.planes[0].flags.writeable and store._pending is not None
        copy = store.read(0)
        copy.planes[0].fill(0)
        assert first.to_bytes() != copy.to_bytes()
        store.read_view(7)
        store.rewind()
        assert first.to_bytes() == store.read_view(0).to_bytes()
    finally:
        store.close()
    assert store._pending is store._reader is None


def test_product_commit_never_clobbers_and_falls_back_across_devices(tmp_path, monkeypatch):
    src, dst = tmp_path / "work.mp4", tmp_path / "成品.mp4"
    src.write_bytes(b"complete")
    dst.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        _commit(src, dst, False, Event())
    assert dst.read_bytes() == b"keep" and src.is_file()
    cancel = Event()
    cancel.set()
    with pytest.raises(media.Cancelled):
        _commit(src, dst, True, cancel)
    assert dst.read_bytes() == b"keep"
    real_replace = os.replace
    def cross_device(old, new):
        if Path(old) == src:
            raise OSError(errno.EXDEV, "cross device")
        real_replace(old, new)
    monkeypatch.setattr(os, "replace", cross_device)
    _commit(src, dst, True, Event())
    assert dst.read_bytes() == src.read_bytes() and not list(tmp_path.glob("*.partial.mp4"))
