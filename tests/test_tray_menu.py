"""The tray menu: Device (Auto / GPU / CPU) and Open Logs. Builds the real menu without showing it.
Run: python tests/test_tray_menu.py"""
import json
import os
import tempfile

os.environ["VOICELY_HOME"] = tempfile.mkdtemp()
os.environ.pop("VOICELY_PROVIDER", None)
from voicely import app, engine  # noqa: E402

opened = []
app.os.startfile = opened.append


def tray(cuda_build, cuda_error=None):
    engine.cuda_build, engine.cuda_error = (lambda: cuda_build), (lambda: cuda_error)
    a = app.App.__new__(app.App)  # the menu only, no Tk window
    a.cfg = {**app.DEFAULTS, "model": engine.DEFAULT_MODEL}
    a.mic = a.call = a.download_status = a.last_audio = None
    a.transcribing = False
    a.ui = lambda fn, *args: fn(*args)
    a.build_icon()
    return a, {item.text: item for item in a.icon.menu.items if item.text}


a, items = tray(cuda_build=True)
device = next(item for text, item in items.items() if text.startswith("Device:"))
assert device.text == "Device: Auto"
choices = {item.text: item for item in device.submenu.items}
auto = "Auto (GPU; CPU while a game is fullscreen)"
assert list(choices) == [auto, "GPU (CUDA)", "CPU"]
assert choices[auto].checked and all(item.enabled for item in choices.values())

# The label says when the loaded model gave the GPU to a game.
app._engine.model_id = engine.DEFAULT_MODEL
app._engine._asr, app._engine._loaded, app._engine.provider, app._engine.gaming = object(), engine.DEFAULT_MODEL, "cpu", True
assert device.text == "Device: Auto · running on CPU (fullscreen app)"
app._engine.provider, app._engine.gaming = "cuda", False
assert device.text == "Device: Auto · running on GPU"
app._engine._asr = None

choices["CPU"](a.icon)  # picking it writes config.json, which the engine reads on the next dictation
assert engine.provider_setting() == "cpu" and choices["CPU"].checked and device.text == "Device: CPU"
choices["GPU (CUDA)"](a.icon)
assert engine.provider_setting() == "cuda" and device.text == "Device: GPU"

# Without the CUDA build, or without a working GPU, the GPU choice is greyed out and says why.
a, items = tray(cuda_build=False)
gpu = next(i for t, i in items.items() if t.startswith("Device:")).submenu.items[1]
assert not gpu.enabled and "install.ps1 -Cuda" in gpu.text
a, items = tray(cuda_build=True, cuda_error="cudnn64_9.dll not found")
gpu = next(i for t, i in items.items() if t.startswith("Device:")).submenu.items[1]
assert not gpu.enabled and "cudnn64_9.dll" in gpu.text

# A menu pick must not erase manual edits to config.json.
a, items = tray(cuda_build=True)
device = next(item for text, item in items.items() if text.startswith("Device:"))
gpu = next(i for i in device.submenu.items if i.text.startswith("GPU (CUDA)"))
assert gpu.enabled
gpu(a.icon)  # memory now holds provider=cuda
assert a.cfg["provider"] == "cuda"
engine.CONFIG.write_text(json.dumps({"provider": "cpu", "hotwords": True, "model": "parakeet-ultra"}), "utf-8")
output = next(item for text, item in items.items() if text.startswith("Output:"))
clipboard = next(i for i in output.submenu.items if i.text == "Copy to Clipboard")
clipboard(a.icon)
saved = json.loads(engine.CONFIG.read_text("utf-8"))
assert saved["output"] == "clipboard" and saved["hotwords"] is True and saved["provider"] == "cpu"

items["Open Logs"](a.icon)
assert opened == [app.LOGS] and app.LOGS.is_dir()
print("ok")
