"""Local resource policy. The GUI sets this once, spawned workers get a snapshot."""
import os

MAX_WORKERS = 8
MAX_MEMORY_PERCENT = 90
_enabled = False


def cpu_count():
    count = getattr(os, 'process_cpu_count', os.cpu_count)() or 1
    if hasattr(os, 'sched_getaffinity'):
        try:
            count = min(count, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    return max(1, min(count, 256))


def unlocked():
    return _enabled


def set_unlocked(enabled):
    global _enabled
    _enabled = bool(enabled)


def default_threads():
    return cpu_count() if unlocked() else min(8, cpu_count())


def local_slots():
    return max(1, min(MAX_WORKERS, cpu_count() // 4))


def import_workers(count, memory):
    limit = 3
    if unlocked() and count > 4:
        # Probes run external processes. Budget for codec initialisation too.
        headroom = memory['available'] - 768 * 1024**2
        limit = max(1, min(MAX_WORKERS, cpu_count() // 2, headroom // (256 * 1024**2)))
    return min(count, limit)


def parallelism(clips, requested, memory):
    """Keep explicit legacy modes. Larger pools are adaptive upper bounds."""
    if type(requested) is not int or not 1 <= requested <= MAX_WORKERS:
        raise ValueError(f'同时运行数应为 1 到 {MAX_WORKERS}')
    if requested <= 2:
        return requested
    ready = [clip for clip in clips if clip.ready]
    if not ready:
        return 1
    # Include interpreter, proxy/precision scratch, multi-frame codec buffers
    # and at least one frame per stage. GrayFrameCache separately rechecks RAM.
    pixels = max(c.info.width * c.info.height for c in ready)
    working_set = 448 * 1024**2 + pixels * 64
    percent = min(c.settings.memory_percent for c in ready)
    from .performance import cache_budget
    headroom = cache_budget(percent, memory)
    return max(1, min(len(ready), requested, local_slots(), headroom // working_set))
