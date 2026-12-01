"""Local protocol tests with fake libraries; no Torch/Docker installation needed."""
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

BOOTSTRAP = (pathlib.Path(__file__).resolve().parents[1] / "runtimes/ml/preload.py").read_text(encoding="utf-8")
READY = b"RYU_READY_ML_V1\n"


def frame(code, stdin=b""):
    data = code.encode("utf-8")
    return struct.pack("!I", len(data)) + data + stdin


class BootstrapTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = pathlib.Path(self.temp.name)
        (self.path/"numpy.py").write_text("import os\nprint('import log')\nos.write(2,b'import stderr')\n")
        (self.path/"torch.py").write_text("import types\nversion=types.SimpleNamespace(cuda=None)\n")

    def run_bootstrap(self, payload, numpy_only=False):
        prefix = f"import sys, os; sys.path.insert(0,{str(self.path)!r})\n"
        prefix += "if os.name == 'nt':\n import msvcrt\n for fd in (0,1,2): msvcrt.setmode(fd,os.O_BINARY)\n"
        prefix += "for stream in (sys.stdin,sys.stdout,sys.stderr): stream.reconfigure(encoding='utf-8',newline='')\n"
        if numpy_only:
            prefix += "RYU_PRELOAD_TORCH = False\n"
        return subprocess.run([sys.executable,"-I","-B","-u","-X","utf8","-c",prefix+BOOTSTRAP],
                              input=payload,capture_output=True,timeout=10)

    def test_ready_stdin_main_and_streams(self):
        code = """import sys, __main__
assert 'numpy' in sys.modules and 'torch' in sys.modules
assert sys.argv == ['-c']
assert globals() is __main__.__dict__
assert 'dispatch' not in globals()
print(sys.stdin.read(),end='')
print('actual stderr',file=sys.stderr)
"""
        message = "é こんにちは\n".encode()
        proc = self.run_bootstrap(frame(code,message))
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertEqual(proc.stdout,READY+message)
        self.assertEqual(proc.stderr,b"actual stderr\n")

    def test_exit_and_single_use(self):
        proc = self.run_bootstrap(frame("raise SystemExit(7)"))
        self.assertEqual(proc.returncode,7)
        self.assertEqual(proc.stdout,READY)
        proc = self.run_bootstrap(frame("print('first')")+frame("print('second')"))
        self.assertEqual(proc.returncode,0)
        self.assertEqual(proc.stdout,READY+b"first\n")

    def test_invalid_frame(self):
        for payload in (struct.pack("!I",0),struct.pack("!I",65537),struct.pack("!I",10)+b"short"):
            proc = self.run_bootstrap(payload)
            self.assertNotEqual(proc.returncode,0)
            self.assertEqual(proc.stdout,READY)

    def test_numpy_only_does_not_import_torch(self):
        (self.path/"torch.py").write_text("raise ImportError('must not import torch')")
        proc = self.run_bootstrap(frame("import sys; assert 'numpy' in sys.modules; assert 'torch' not in sys.modules; print('numpy-only')"), True)
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertEqual(proc.stdout,b"RYU_READY_NUMPY_V1\nnumpy-only\n")
        self.assertEqual(proc.stderr,b"")

    def test_import_failure_no_ready(self):
        (self.path/"torch.py").write_text("raise ImportError('mock preload failure')")
        proc = self.run_bootstrap(frame("print('must not execute')"))
        self.assertNotEqual(proc.returncode,0)
        self.assertEqual(proc.stdout,b"")
        self.assertIn(b"mock preload failure",proc.stderr)


if __name__ == "__main__":
    unittest.main()
