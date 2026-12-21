"""A phrase that fails on CUDA is decoded again on the CPU instead of failing the dictation; the next
phrase tries the GPU again. Happens when cublas and cublasLt load from different CUDA 12 copies,
with CUBLAS_STATUS_INVALID_VALUE; cuda_error() now prevents that, and the CPU fallback stays as a
safety net. Run: python tests/test_cuda_fallback.py"""
import os
import tempfile
import types

import numpy as np

os.environ["VOICELY_HOME"] = tempfile.mkdtemp()
from voicely import engine  # noqa: E402


class Asr:
    def __init__(self, name, failures=0):
        self.name, self.failures, self.calls = name, failures, 0

    def create_stream(self):
        return types.SimpleNamespace(accept_waveform=lambda sr, x: None, result=None)

    def decode_stream(self, s):
        self.calls += 1
        if self.failures:
            self.failures -= 1
            raise RuntimeError("Non-zero status code returned while running MatMul node. CUBLAS failure 7")
        s.result = types.SimpleNamespace(timestamps=[], tokens=[], text=f"heard on {self.name}")


gpu, cpu = Asr("gpu", failures=1), Asr("cpu")
built = []
engine._create = lambda sherpa, model_id, provider, files=None: built.append((provider, files["dir"])) or cpu


class GpuEngine(engine.Engine):
    def _recognizer(self):
        self.provider, self._loaded = "cuda", "parakeet-ultra"
        return gpu

    def _chunks(self, samples):  # one phrase per recording here; the VAD is tested elsewhere
        yield 0.0, samples


e = GpuEngine()
chunk = np.zeros(16000, np.float32)
assert [s["text"] for s in e.decode(0.0, chunk)] == ["heard on cpu"]  # the failing phrase is not lost
assert built == [("cpu", engine.CATALOG["parakeet-ultra"]["gpu"]["dir"])]  # whatever build is on disk
assert [s["text"] for s in e.decode(1.0, chunk)] == ["heard on gpu"] and gpu.calls == 2  # GPU again
assert [s["text"] for s in e.transcribe(np.zeros(3 * 16000, np.float32))] == ["heard on gpu"]

gpu.failures = 1
assert [s["text"] for s in e.transcribe(np.zeros(3 * 16000, np.float32))] == ["heard on cpu"]  # files too
assert len(built) == 1  # the CPU stand-in is built once and kept until the model unloads

e.provider = "cpu"  # on the CPU there is nothing to fall back to: the error surfaces


class CpuEngine(engine.Engine):
    def _recognizer(self):
        self.provider, self._loaded = "cpu", "parakeet-ultra"
        return Asr("cpu", failures=1)


try:
    CpuEngine().decode(0.0, chunk)
    raise SystemExit("a CPU failure was swallowed")
except RuntimeError:
    pass
print("ok")
