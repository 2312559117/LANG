"""Bounded Windows pipes for high-throughput FFmpeg raw frame streams."""
import os
import subprocess


def _windows_pair():
    import _winapi
    import msvcrt

    def stream(handle, mode, access):
        try:
            fd = msvcrt.open_osfhandle(handle, access | os.O_BINARY)
        except BaseException:
            _winapi.CloseHandle(handle)
            raise
        return os.fdopen(fd, mode)

    read, write = _winapi.CreatePipe(None, 1024 * 1024)
    try:
        reader = stream(read, "rb", os.O_RDONLY)
    except BaseException:
        _winapi.CloseHandle(write)
        raise
    try:
        return reader, stream(write, "wb", os.O_WRONLY)
    except BaseException:
        reader.close()
        raise


def open_raw_process(command, *, stdin, stdout, **options):
    """Popen owns the parent end. Close the child end here for reliable EOF."""
    direction = "stdout" if stdout == subprocess.PIPE else "stdin"
    if os.name == "nt" and (stdout == subprocess.PIPE) != (stdin == subprocess.PIPE):
        try:
            reader, writer = _windows_pair()
        except (ImportError, OSError, AttributeError, ValueError):
            # A restricted host or an alternate interpreter can use Popen's pipe.
            pass
        else:
            parent, child = (reader, writer) if direction == "stdout" else (writer, reader)
            try:
                with child:
                    streams = dict(stdin=stdin, stdout=stdout)
                    streams[direction] = child
                    process = subprocess.Popen(command, **streams, **options)
                setattr(process, direction, parent)
                return process
            except BaseException:
                parent.close()
                raise
    return subprocess.Popen(command, stdin=stdin, stdout=stdout, **options)
