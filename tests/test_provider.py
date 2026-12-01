"""Where the models run: config.json "provider" = auto | cuda | cpu. Run: python tests/test_provider.py"""
import json
import os
import shutil
import tempfile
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
    print("ok")
finally:
    os.environ.pop("VOICELY_PROVIDER", None)
    shutil.rmtree(home, ignore_errors=True)
