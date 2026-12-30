"""Atomic, bounded local workspace generations; never overwrite user projects."""
from copy import deepcopy
from collections import OrderedDict
from dataclasses import fields, replace
import numpy as np
from pathlib import Path
import hashlib,json,re,shutil,time,uuid,math
from .media import check_cancel
from .sequence import sequence_parts, encode_track_result, read_sequence
from .workspace_data import atomic_json,data_root

MAX_MEMORY=64*1024**2
MAX_DISK=1024**3
GENERATION=re.compile(r'[0-9a-f]{32}\.locksequence')


def _entry(value):
    if not isinstance(value,dict):return None
    stamp=value.get('time');names=value.get('names');count=value.get('count')
    if type(stamp) not in (int,float) or not math.isfinite(stamp) or not 0<=stamp<=32503680000:return None
    if type(count) is not int or not 1<=count<=500 or not isinstance(value.get('view'),dict):return None
    if not isinstance(names,list) or len(names)>3 or not all(isinstance(name,str) and len(name)<=512 for name in names):return None
    if not isinstance(value.get('file'),str) or not GENERATION.fullmatch(value['file']):return None
    if any(not isinstance(value.get(key),str) or not re.fullmatch('[0-9a-f]{64}',value[key]) for key in ('digest','sha256')):return None
    return value


def freeze_clips(clips):
    total=0
    for clip in clips:
        if clip.track is not None:
            track=clip.track
            total+=sum(value.nbytes for value in (track.positions,track.boxes,track.confidence,track.homographies,track.confidence_grids) if value is not None)
            total+=track.count*16
    if total>MAX_MEMORY:raise ValueError('自动保存快照超过64 MiB预算，请分开保存素材序列；当前工程未修改')
    # These two large validated lists contain only immutable str/bool values.
    # Copy their storage in C instead of dispatching deepcopy for every frame.
    memo = {}
    for clip in clips:
        if clip.track is not None:
            for values in (clip.track.states, clip.track.performance.get("computed_frames")):
                if isinstance(values, list):
                    memo[id(values)] = values.copy()
    return [replace(clip,info=replace(clip.info),settings=deepcopy(clip.settings),anchors=deepcopy(clip.anchors),
        track=deepcopy(clip.track,memo),precision_info=None,retrack_previous=None,tracking_resume=None,
        timebar_state=deepcopy(clip.timebar_state),tracking_sections=deepcopy(clip.tracking_sections),
        review_marks=dict(clip.review_marks)) for clip in clips]


def _manifest(folder):
    path=Path(folder)/'manifest.json'
    if not path.exists():return None
    if path.stat().st_size>1024**2:raise ValueError('自动保存索引超过读取预算')
    value=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value,dict) or value.get('format')!='tomato-workspace-recovery' or value.get('version')!=1:raise ValueError('自动保存索引版本不支持')
    latest,previous=_entry(value.get('latest')),_entry(value.get('previous'))
    if latest is None:
        latest,previous=previous,None
    if latest is None:raise ValueError('自动保存索引没有有效记录，原文件已保留')
    value=dict(value,latest=latest,previous=previous)
    for key in ('clean','acknowledged'):value[key]=value.get(key) is True
    return value


def _generation(folder,name):
    if not isinstance(name,str) or not GENERATION.fullmatch(name):raise ValueError('自动保存文件名无效')
    path=(Path(folder)/name).resolve()
    if path.parent!=Path(folder).resolve():raise ValueError('自动保存文件不在所属目录中')
    return path


def _track_key(track, total_frames):
    """Hash all persisted fields. In-place edits must invalidate cached JSON too."""
    digest = hashlib.sha256()
    metadata = {}
    for field in fields(track):
        value = getattr(track, field.name)
        if isinstance(value, np.ndarray) and value.dtype.kind in "fiub":
            array = np.ascontiguousarray(value)
            digest.update(json.dumps([field.name, array.dtype.str, array.shape]).encode())
            digest.update(memoryview(array).cast("B"))
        else:
            metadata[field.name] = value
    digest.update(json.dumps([total_frames, metadata], ensure_ascii=False,
                             default=lambda x: x.tolist(), separators=(",", ":")).encode())
    return digest.digest()


class TrackEncodingCache:
    """Single-writer, per-window cache. No mutable tracks or disk references."""
    def __init__(self, budget=32 * 1024**2):
        self.budget = budget
        self.entries = OrderedDict()
        self.size = 0

    def encode(self, track, total_frames):
        key = _track_key(track, total_frames)
        if key in self.entries:
            # JSON can normalize key types. Always validate the current model.
            track.validate(total_frames)
            self.entries.move_to_end(key)
            return self.entries[key]
        encoded = encode_track_result(track, total_frames)
        if len(encoded) <= self.budget:
            while self.size + len(encoded) > self.budget:
                self.size -= len(self.entries.popitem(last=False)[1])
            self.entries[key] = encoded
            self.size += len(encoded)
        return encoded


def _verified_generation(folder, entry, cancel=None):
    path = _generation(folder, entry["file"])
    if path.stat().st_size > 100 * 1024**2:
        raise ValueError("自动保存文件过大")
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        block = memoryview(bytearray(256 * 1024))
        while size := stream.readinto(block):
            if cancel is not None:
                check_cancel(cancel)
            digest.update(block[:size])
    if digest.hexdigest() != entry["sha256"]:
        raise ValueError("自动保存校验失败")
    digest.update(json.dumps(entry["view"], sort_keys=True, ensure_ascii=False, allow_nan=False).encode())
    if digest.hexdigest() != entry["digest"]:
        raise ValueError("自动保存视图校验失败")
    return path


def save_sequence(path, encoded):
    # The UUID is invisible to recovery until manifest.json is committed.
    stream = path.open("xb")  # Never clean up a file we failed to create.
    written = False
    try:
        with stream:
            for part in encoded if isinstance(encoded, list) else (encoded,):
                if stream.write(part) != len(part):
                    raise OSError("自动保存写入不完整，已保留上次记录")
        written = True
    finally:
        if not written:
            path.unlink(missing_ok=True)


def write_workspace(clips, view, folder, cancel, progress=None, *, track_cache=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    check_cancel(cancel)
    view_bytes = json.dumps(view, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    if len(view_bytes) > 480 * 1024:
        raise ValueError("工作区视图和草稿过大，未覆盖上次自动保存")
    previous = _manifest(folder)
    prior_entry = None
    if previous:
        for candidate in (previous["latest"], previous["previous"]):
            if candidate is None:
                continue
            try:
                _verified_generation(folder, candidate, cancel)
            except (OSError, ValueError):
                continue
            prior_entry = candidate
            break

    def encode(track, total_frames):
        check_cancel(cancel)
        encoder = track_cache.encode if track_cache is not None else encode_track_result
        return encoder(track, total_frames)

    # Hash once before creating any files. Identical requests leave both
    # generations and their timestamps untouched, even after an app restart.
    parts = sequence_parts(clips, encode_track=encode)
    check_cancel(cancel)
    size = sum(map(len, parts))
    checksum = hashlib.sha256()
    for part in parts:
        checksum.update(part)
    sha256 = checksum.hexdigest()
    checksum.update(view_bytes)
    digest = checksum.hexdigest()
    if size > MAX_DISK:
        raise OSError("自动保存超过空间上限，请在恢复管理中清理不需要的旧记录")
    if (previous and prior_entry is previous["latest"] and prior_entry["digest"] == digest
            and prior_entry["sha256"] == sha256):
        return dict(saved=False, time=prior_entry["time"], folder=str(folder), bytes_written=0)

    # Rotate two independently verified generations when only the selection,
    # zoom or editor view changed. Never alias both recovery slots to one file.
    backup = previous.get("previous") if previous else None
    if (backup and prior_entry is previous["latest"] and
            backup["file"] != prior_entry["file"] and backup["sha256"] == sha256):
        try:
            reusable = _verified_generation(folder, backup, cancel)
        except (OSError, ValueError):
            pass  # The last good generation remains the fallback for a fresh save.
        else:
            stamp = time.time()
            entry = dict(backup, digest=digest, view=view, time=stamp, count=len(clips),
                         names=[Path(clip.info.path).name for clip in clips[:3]])
            check_cancel(cancel)
            atomic_json(folder / "manifest.json", dict(previous, clean=False, acknowledged=False,
                                                        latest=entry, previous=prior_entry))
            return dict(saved=True, time=stamp, folder=str(folder), file=str(reusable), bytes_written=0)

    used = sum(path.stat().st_size for path in folder.parent.glob("*/*.locksequence") if path.is_file())
    if used + size > MAX_DISK:
        raise OSError("自动保存空间接近1 GiB上限，请在恢复管理中清理不需要的旧记录")
    if shutil.disk_usage(folder).free < 256 * 1024**2:
        raise OSError("磁盘空间不足256 MiB，已保留上次自动保存")
    generation = folder / (uuid.uuid4().hex + ".locksequence")
    check_cancel(cancel)
    save_sequence(generation, parts)
    committed = False
    try:
        check_cancel(cancel)
        stamp = time.time()
        entry = dict(file=generation.name, digest=digest, sha256=sha256, view=view, time=stamp,
                     count=len(clips), names=[Path(clip.info.path).name for clip in clips[:3]])
        manifest = dict(format="tomato-workspace-recovery", version=1, clean=False,
                        acknowledged=False, latest=entry, previous=prior_entry)
        check_cancel(cancel)
        atomic_json(folder / "manifest.json", manifest)
        committed = True
        keep = {entry["file"], (prior_entry or {}).get("file")}
        for path in folder.glob("*.locksequence"):
            if path.name not in keep and GENERATION.fullmatch(path.name) and not path.is_symlink():
                try:
                    path.unlink(missing_ok=True)
                except OSError as error:
                    from .logging import get_logger
                    get_logger("autosave").warning("新快照已提交，旧代暂未清理 %s", error)
        return dict(saved=True, time=stamp, folder=str(folder), file=str(generation), bytes_written=size)
    finally:
        if not committed:
            generation.unlink(missing_ok=True)


def recover_workspace(folder):
    manifest=_manifest(folder)
    if manifest is None:raise ValueError('没有找到自动保存索引')
    errors=[]
    for entry in (manifest.get('latest'),manifest.get('previous')):
        if not isinstance(entry,dict):continue
        try:
            path=_verified_generation(folder,entry)
            return read_sequence(path),entry.get('view',{}),entry
        except Exception as error:errors.append(str(error))
    raise ValueError('自动保存及备用代均无法读取：'+'；'.join(errors))


def list_workspaces(root=None):
    root=Path(root) if root else data_root()/'workspace-recovery';result=[]
    if root.is_dir():
        for folder in root.iterdir():
            if not folder.is_dir() or not re.fullmatch('[0-9a-f]{32}',folder.name):continue
            try:
                manifest=_manifest(folder)
                if manifest and isinstance(manifest.get('latest'),dict):result.append(dict(folder=str(folder),**manifest))
            except (OSError,ValueError,TypeError):continue
    return sorted(result,key=lambda item:item['latest'].get('time',0),reverse=True)


def mark_workspace(folder,**fields):
    manifest=_manifest(folder)
    if manifest is not None:
        manifest.update({k:bool(v) for k,v in fields.items() if k in ('clean','acknowledged')})
        atomic_json(Path(folder)/'manifest.json',manifest)


def remove_workspace(root,folder,current=None):
    root=Path(root).resolve();folder=Path(folder).resolve()
    if folder.parent!=root or not re.fullmatch('[0-9a-f]{32}',folder.name) or current and folder==Path(current).resolve():
        raise ValueError('不能清理当前会话或所属目录外的恢复记录')
    # Remove only known data files; never traverse an imported path or link.
    for path in folder.iterdir():
        if path.is_symlink() or path.is_dir():raise ValueError('恢复目录含未知条目，未清理')
        if path.name!='manifest.json' and not GENERATION.fullmatch(path.name):raise ValueError('恢复目录含未知文件，未清理')
    for path in folder.iterdir():path.unlink()
    folder.rmdir()


def restore_saved_workspace(folder,cancel,progress=None):
    from .sequence import restore_sequence
    check_cancel(cancel);clips,view,entry=recover_workspace(folder)
    restored=restore_sequence(clips,cancel,progress);check_cancel(cancel)
    return dict(clips=restored,view=view,entry=entry,folder=str(folder))
