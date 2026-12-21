from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .common import ROOT, scrub_environment


def child_options():
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def terminate_tree(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
    else:
        # Helpers use their own sessions so an individual timed-out check can be
        # killed. Include descendants across process groups when cancelling a job.
        descendants = []
        def collect(pid):
            task_root = Path(f"/proc/{pid}/task")
            try:
                children = set()
                for thread in task_root.iterdir():
                    try:
                        children.update(int(value) for value in (thread / "children").read_text().split())
                    except (OSError, ValueError):
                        pass
                for child in children:
                    collect(child); descendants.append(child)
            except OSError:
                pass
        collect(process.pid)
        for pid in descendants:
            try: os.kill(pid, signal.SIGTERM)
            except ProcessLookupError: pass
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=2)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
        for pid in descendants:
            try: os.kill(pid, signal.SIGKILL)
            except ProcessLookupError: pass


def set_memory_limit(memory_mb):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        class BASIC(ctypes.Structure):
            _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("flags", wintypes.DWORD),
                        ("min", ctypes.c_size_t), ("max", ctypes.c_size_t), ("active", wintypes.DWORD),
                        ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD)]
        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in ("r", "w", "o", "rb", "wb", "ob")]
        class EXT(ctypes.Structure):
            _fields_ = [("basic", BASIC), ("io", IO), ("process_memory", ctypes.c_size_t),
                        ("job_memory", ctypes.c_size_t), ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]
        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.CreateJobObjectW.restype = wintypes.HANDLE
        api.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        api.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        api.GetCurrentProcess.restype = wintypes.HANDLE
        handle = api.CreateJobObjectW(None, None)
        limits = EXT(); limits.basic.flags = 0x100 | 0x2000
        limits.process_memory = memory_mb * 1024 * 1024
        if not api.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)) or not api.AssignProcessToJobObject(handle, api.GetCurrentProcess()):
            raise OSError("Could not apply process memory limit")
        return handle
    import resource
    size = memory_mb * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (size, size))
    return None


def run_helper(mode: str, context: Path, *, timeout=120, memory_mb=2048, cancelled=lambda: False, on_output=lambda value: None):
    output = context.parent / (context.stem + ".output.txt")
    env = scrub_environment()
    with output.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen([sys.executable, "-B", "-m", "pipeline_new.runtime", mode,
                                    str(context), str(memory_mb)], cwd=ROOT, env=env,
                                   stdout=stream, stderr=subprocess.STDOUT, **child_options())
        deadline = time.monotonic() + timeout
        position = 0
        try:
            while process.poll() is None:
                if cancelled():
                    raise RuntimeError("Task cancelled")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Python worker time limit exceeded: mode={mode}, limit_seconds={timeout}")
                with output.open(encoding="utf-8", errors="replace") as tail:
                    tail.seek(position)
                    for line in tail:
                        on_output(line.rstrip())
                    position = tail.tell()
                time.sleep(0.1)
        finally:
            terminate_tree(process)
    # Keep logs bounded in the caller; the helper's output is never API context
    # unless explicitly returned by an allowed tool.
    text = output.read_text(encoding="utf-8", errors="replace")
    if process.returncode != 0:
        raise ValueError(text[-16000:] or "Python worker failed")
    return text[-16000:]
