"""Device "Auto" leaves the GPU to a game: with a fullscreen app in front, the model loads on the CPU.
Run: python tests/test_gaming.py"""
import json
import os
import tempfile

os.environ["VOICELY_HOME"] = tempfile.mkdtemp()
os.environ.pop("VOICELY_PROVIDER", None)
from voicely import engine  # noqa: E402

# A window that covers its whole monitor is fullscreen; a maximized one stops at the taskbar.
monitor = (0, 0, 2560, 1440)
assert engine.covers((0, 0, 2560, 1440), monitor)
assert engine.covers((-8, -8, 2568, 1448), monitor)  # borders hanging off the screen
assert not engine.covers((-8, -8, 2568, 1400), monitor)  # maximized above a 48 px taskbar
assert not engine.covers((2560, 0, 5120, 1440), monitor)  # fullscreen on the other monitor

built = []
engine.ensure_models = lambda *a, **k: None
engine.cuda_build, engine.cuda_error = (lambda: True), (lambda: None)
engine._create = lambda sherpa, model_id, provider, files=None: built.append((provider, (files or {}).get("dir"))) or object()
gaming = [False]
engine.fullscreen_app = lambda: gaming[0]
int8 = engine.CATALOG["parakeet-ultra"]["dir"]
(engine.MODELS / int8).mkdir(parents=True)


def dictation(e):
    e.load()  # the hotkey press: the model loads while you speak
    e._recognizer()  # every phrase asks for it again


e = engine.Engine()
e.model_id = "parakeet-ultra"
dictation(e)
assert built[-1][0] == "cuda" and e.provider == "cuda"

gaming[0] = True  # a game goes fullscreen in the middle of a dictation: no reload until the next one
e._recognizer()
assert len(built) == 1

dictation(e)  # the next dictation with the game in front: CPU, int8 build, no download
assert built[-1] == ("cpu", int8) and e.provider == "cpu" and len(built) == 2
dictation(e)
assert len(built) == 2  # stays loaded while the game runs

gaming[0] = False  # the game closed: back to the GPU on the next dictation
dictation(e)
assert built[-1][0] == "cuda" and len(built) == 3

# Only Auto gives way: GPU picked by hand stays on the GPU.
engine.CONFIG.write_text(json.dumps({"provider": "cuda"}), "utf-8")
gaming[0] = True
dictation(e)
assert built[-1][0] == "cuda"

# A fullscreen app counts as busy for the idle unload too: the model leaves memory after 1 minute.
engine.win32api.GlobalMemoryStatusEx = lambda: {"MemoryLoad": 40}
assert engine.system_busy()
gaming[0] = False
assert not engine.system_busy()
print("ok")
