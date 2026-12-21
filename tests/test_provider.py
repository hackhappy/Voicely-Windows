"""Where the models run: config.json "provider" = auto | cuda | cpu. Run: python tests/test_provider.py"""
import json
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path

home = Path(tempfile.mkdtemp())
os.environ["VOICELY_HOME"] = str(home)
os.environ.pop("VOICELY_PROVIDER", None)
from voicely import engine  # noqa: E402

try:
    pick = engine.pick_provider
    assert pick("auto", cuda_build=True, cuda_error=None) == ("cuda", "")
    assert pick("cuda", cuda_build=True, cuda_error=None) == ("cuda", "")
    assert pick("cpu", cuda_build=True, cuda_error=None) == ("cpu", "")
    assert pick("auto", cuda_build=False, cuda_error=None) == ("cpu", "")  # the plain wheel: CPU, nothing to report
    provider, note = pick("cuda", cuda_build=False, cuda_error=None)
    assert provider == "cpu" and "install.ps1 -Cuda" in note  # asked for CUDA on a CPU-only build: say how to fix it
    provider, note = pick("auto", cuda_build=True, cuda_error="cudnn64_9.dll not found")
    assert provider == "cpu" and "cudnn64_9.dll" in note  # a broken CUDA setup never stops dictation
    assert pick("nonsense", cuda_build=True, cuda_error=None) == ("cuda", "")  # unknown value: same as auto

    assert engine.provider_setting() == "auto"
    engine.CONFIG.write_text(json.dumps({"provider": "CPU"}), "utf-8")
    assert engine.provider_setting() == "cpu"
    os.environ["VOICELY_PROVIDER"] = "cuda"  # the environment wins, for benchmarks
    assert engine.provider_setting() == "cuda"
    os.environ["VOICELY_PROVIDER"] = "GPU"  # "gpu" is what people type
    assert engine.provider_setting() == "cuda"
    os.environ.pop("VOICELY_PROVIDER")

    # cuda_error() probes exactly once even when several threads race at startup (tray menu + main thread).
    calls = []
    real_probe = engine._probe_cuda

    def slow_probe():
        calls.append(1)
        time.sleep(0.05)
        return "probe result"

    barrier = threading.Barrier(4)
    results = [None] * 4

    def worker(i):
        barrier.wait()
        results[i] = engine.cuda_error()

    engine._probe_cuda = slow_probe
    engine._cuda.clear()
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    engine._probe_cuda = real_probe
    engine._cuda.clear()
    assert calls == [1], f"_probe_cuda ran {len(calls)} times, expected 1"
    assert results == ["probe result"] * 4

    # Switching the device in the tray reloads the model on the next dictation.
    built = []
    engine.ensure_models = lambda *a, **k: None
    engine.cuda_build = lambda: True
    engine.cuda_error = lambda: None
    engine.fullscreen_app = lambda: False  # not whatever game is on this desktop (see test_gaming.py)
    engine._create = lambda sherpa, model_id, provider, files=None: built.append(provider) or object()
    e = engine.Engine()
    e.model_id = "parakeet-ultra"
    engine.CONFIG.write_text(json.dumps({"provider": "cpu"}), "utf-8")
    e.load()
    e.load()  # same setting: no reload
    engine.CONFIG.write_text(json.dumps({"provider": "auto"}), "utf-8")
    e.load()
    assert built == ["cpu", "cuda"] and e.provider == "cuda"
    print("ok")
finally:
    os.environ.pop("VOICELY_PROVIDER", None)
    shutil.rmtree(home, ignore_errors=True)
