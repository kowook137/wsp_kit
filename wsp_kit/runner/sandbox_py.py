"""Run an agent-written python file with a CPython audit hook that confines file access.

usage: python -I sandbox_py.py <workspace> <script.py> [args...]
Allowed: read+write inside <workspace>; read-only inside the python environment (sys.prefix and sys.base_prefix,
i.e. installed packages only -- the kit itself is NOT installed there), /usr, /proc, /sys, /dev/null|urandom.
Denied: every other path (kit code, job dirs, other workspaces, data), subprocesses, exec, sockets, symlinks, chdir
out of the workspace, ctypes after start-up. The hook cannot be removed once installed (PEP 578).
"""
import os, sys

WS = os.path.realpath(sys.argv[1])
ENV = os.path.realpath(sys.prefix)
BASE_ENV = os.path.realpath(sys.base_prefix)
RO = [ENV, BASE_ENV, "/usr/", "/proc/", "/sys/", "/dev/null", "/dev/urandom", "/etc/ld.so.cache", "/etc/localtime", "/tmp/torchinductor"]
_real = os.path.realpath


def _inside(p, roots):
    return any(p == r.rstrip("/") or p.startswith(r if r.endswith("/") else r + "/") for r in roots)


def _check_path(path, write):
    if isinstance(path, int):
        return
    if isinstance(path, bytes):
        path = path.decode(errors="replace")
    p = _real(os.path.join(os.getcwd(), str(path)))
    if _inside(p, [WS]):
        return
    if not write and _inside(p, RO):
        return
    raise PermissionError(f"sandbox: access to {path!r} is not allowed")


BLOCK = {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
         "socket.connect", "socket.bind", "socket.__new__", "os.symlink", "os.link", "pty.spawn", "os.startfile",
         "sys.remote_exec", "os.kill"}


def hook(event, args):
    if event in BLOCK:
        raise PermissionError(f"sandbox: {event} is not allowed")
    if event == "open":
        path, mode, flags = args
        write = (mode is not None and any(c in str(mode) for c in "wax+")) or (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
        _check_path(path, write)
    elif event in ("os.listdir", "os.scandir", "glob.glob", "os.chdir", "os.remove", "os.rename", "os.rmdir",
                   "os.mkdir", "shutil.rmtree", "os.truncate", "os.chmod", "os.utime"):
        p = args[0] if args else "."
        if p is None:
            p = "."
        _check_path(p, event not in ("os.listdir", "os.scandir", "glob.glob"))
    elif event.startswith("ctypes."):
        # numpy/torch are imported (and their ctypes handles created) before the hook is installed;
        # afterwards no foreign-function access at all
        raise PermissionError(f"sandbox: {event} not allowed")


def main():
    script = sys.argv[2]
    os.chdir(WS)
    sys.argv = sys.argv[2:]
    sys.path[:0] = [WS, os.path.join(WS, "wslib")]
    import numpy, torch, ctypes  # noqa: F401  (pre-import: their dlopen happens before the hook)
    for extra in ("torchvision", "PIL.Image"):       # optional packages with native code (image policies)
        try:
            __import__(extra)
        except ImportError:
            pass
    sys.addaudithook(hook)
    import runpy
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
