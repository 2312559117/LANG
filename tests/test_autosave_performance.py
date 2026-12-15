"""Protect the fast path with byte-level checks on the standard v1 format."""
from copy import deepcopy
from pathlib import Path
from threading import Event
import uuid

import numpy as np
import pytest

from lockframe import workspace_autosave as auto
from lockframe.sequence import save_sequence
from test_retime_integration import contract_clip


def test_unchanged_generation_does_not_write_even_after_cache_reset(contract_clip, tmp_path, monkeypatch):
    folder = tmp_path / uuid.uuid4().hex
    view = {"active_index": 0, "selected": [0]}
    cancel = Event()
    first = auto.write_workspace([contract_clip], view, folder, cancel)
    assert first["saved"]
    before = (folder / "manifest.json").read_bytes()
    monkeypatch.setattr(auto, "save_sequence", lambda *_: pytest.fail("wrote unchanged snapshot"))
    monkeypatch.setattr(auto, "atomic_json", lambda *_: pytest.fail("replaced unchanged manifest"))
    result = auto.write_workspace(auto.freeze_clips([contract_clip]), view, folder, cancel,
                                  track_cache=auto.TrackEncodingCache())
    assert not result["saved"] and result["time"] == first["time"]
    assert (folder / "manifest.json").read_bytes() == before


def test_cached_tracks_match_manual_sequence_and_only_reencode_edited_clip(contract_clip, tmp_path, monkeypatch):
    folder = tmp_path / uuid.uuid4().hex
    cache = auto.TrackEncodingCache()
    first, second = contract_clip, deepcopy(contract_clip)
    second.id = uuid.uuid4().hex
    second.track.positions[2, 0] = .31
    for clip in (first, second):
        n = clip.track.count
        clip.track.homographies = np.tile(np.eye(3), (n, 1, 1))
        clip.track.confidence_grids = np.ones((n, 4, 4), dtype=np.float32)
        clip.track.performance["computed_frames"] = [True] * n
    calls = []
    encode = auto.encode_track_result

    def record(track, frames):
        calls.append(track)
        return encode(track, frames)

    monkeypatch.setattr(auto, "encode_track_result", record)

    def commit(active, expected):
        calls.clear()
        snapshot = auto.freeze_clips([first, second])
        result = auto.write_workspace(snapshot, {"active_index": active}, folder, Event(), track_cache=cache)
        assert result["saved"] and len(calls) == expected
        manual = tmp_path / "手动.locksequence"
        save_sequence(manual, snapshot)
        assert Path(result["file"]).read_bytes() == manual.read_bytes()

    commit(0, 2)
    second.frame = second.start + 1
    second.settings.max_zoom = 2.2
    commit(1, 0)
    first.track.confidence_grids[2, 1, 0] = .6
    commit(0, 1)
    first.track.homographies[1, 0, 2] = .015
    commit(0, 1)
    first.track.positions[3, 1] = .53
    commit(0, 1)
    first.track.states[2] = "lost"
    commit(0, 1)
    first.track.performance["quality"] = {"motion_review": [12]}
    commit(0, 1)
    first.track.anchors[first.start] = (.1, .2, .4, .4)
    commit(0, 1)
    restored, view, _ = auto.recover_workspace(folder)
    assert restored[0].track.states[2] == "lost"
    assert restored[0].track.anchors == first.track.anchors
    assert restored[1].settings.max_zoom == 2.2 and restored[1].frame == second.frame
    assert view["active_index"] == 0 and len(list(folder.glob("*.locksequence"))) == 2


def test_cached_result_cannot_hide_invalid_track_or_bad_file(contract_clip, tmp_path):
    cache = auto.TrackEncodingCache()
    folder = tmp_path / uuid.uuid4().hex
    result = auto.write_workspace([contract_clip], {}, folder, Event(), track_cache=cache)
    Path(result["file"]).write_bytes(b"broken")
    retry = auto.write_workspace([contract_clip], {}, folder, Event(), track_cache=cache)
    assert retry["saved"] and auto.recover_workspace(folder)[0][0].track is not None
    contract_clip.track.anchors = {str(k): v for k, v in contract_clip.track.anchors.items()}
    with pytest.raises(ValueError):
        auto.write_workspace([contract_clip], {}, folder, Event(), track_cache=cache)
    assert auto.recover_workspace(folder)[2]["file"] == Path(retry["file"]).name


def test_cache_budget_and_immutable_ui_snapshot(contract_clip):
    track = contract_clip.track
    track.performance["computed_frames"] = [True] * track.count
    snapshot = auto.freeze_clips([contract_clip])[0]
    track.states[1] = "lost"
    track.performance["computed_frames"][1] = False
    assert snapshot.track.states[1] == "tracked" and snapshot.track.performance["computed_frames"][1]
    frames = contract_clip.info.frames
    cache = auto.TrackEncodingCache(budget=1)
    expected = cache.encode(snapshot.track, frames)
    assert cache.size == 0 and not cache.entries
    cache = auto.TrackEncodingCache(budget=len(expected) + 16)
    cache.encode(snapshot.track, frames)
    snapshot.track.states[2] = "lost"
    changed = cache.encode(snapshot.track, frames)
    assert changed != expected and cache.size == len(changed) and len(cache.entries) == 1
    with pytest.raises(ValueError):
        cache.encode(snapshot.track, snapshot.track.end)


def test_corrupt_view_falls_back_and_collision_never_unlinks_an_existing_file(contract_clip, tmp_path, monkeypatch):
    import json
    folder = tmp_path / uuid.uuid4().hex
    cache = auto.TrackEncodingCache()
    for index in (1, 2):
        auto.write_workspace([contract_clip], {"output_step": index}, folder, Event(), track_cache=cache)
    path = folder / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["latest"]["view"]["output_step"] = 99
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert auto.recover_workspace(folder)[1]["output_step"] == 1
    collision = uuid.uuid4()
    target = folder / (collision.hex + ".locksequence")
    target.write_bytes(b"existing file")
    monkeypatch.setattr(auto.uuid, "uuid4", lambda: collision)
    with pytest.raises(FileExistsError):
        auto.write_workspace([contract_clip], {"output_step": 3}, folder, Event(), track_cache=cache)
    assert target.read_bytes() == b"existing file"
    assert auto.recover_workspace(folder)[1]["output_step"] == 1
