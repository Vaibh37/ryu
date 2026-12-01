"""Trusted single-use bootstrap for the opt-in ML standby path.

Loaded from the Rust binary as Python -I -B -u -c. This process receives
exactly one length-prefixed program, executes it once, and exits. Container
restrictions, deadlines, output capture and removal are enforced by Rust.
"""
import os
import struct
import sys
import types


def exact(n):
    parts = bytearray()
    while len(parts) < n:
        chunk = os.read(0, n - len(parts))
        if not chunk:
            raise EOFError("incomplete execution frame")
        parts.extend(chunk)
    return bytes(parts)


def preload():
    # Keep any trusted library import messages out of student stdout/stderr,
    # including native-library writes. Restore both descriptors before READY.
    sys.stdout.flush()
    sys.stderr.flush()
    saved_out, saved_err = os.dup(1), os.dup(2)
    try:
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            try:
                import numpy
                if globals().get("RYU_PRELOAD_TORCH", True):
                    import torch
                    if torch.version.cuda is not None:
                        raise RuntimeError("CPU-only PyTorch required")
                sys.stdout.flush()
                sys.stderr.flush()
            finally:
                os.dup2(saved_out, 1)
                os.dup2(saved_err, 2)
    finally:
        os.close(saved_out)
        os.close(saved_err)


def dispatch():
    preload()
    if globals().get("RYU_PRELOAD_TORCH", True):
        os.write(1, b"RYU_READY_ML_V1\n")
    else:
        os.write(1, b"RYU_READY_NUMPY_V1\n")
    length = struct.unpack("!I", exact(4))[0]
    if not 1 <= length <= 65536:
        raise ValueError("invalid execution frame")
    code = exact(length).decode("utf-8")
    # Do not execv: that would discard the preloaded interpreter.
    # Give the single submitted program its own __main__ module/namespace.
    # Imported library state is deliberately visible within this one job.
    main = types.ModuleType("__main__")
    main.__loader__ = sys.modules["__main__"].__loader__
    sys.modules["__main__"] = main
    sys.argv = ["-c"]
    exec(compile(code, "<string>", "exec", dont_inherit=True), main.__dict__)


dispatch()
