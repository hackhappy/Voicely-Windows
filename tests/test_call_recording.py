"""Call recording must say which track failed to open instead of claiming microphone + system audio.
Run: python tests/test_call_recording.py"""
import os
import shutil
import sys
import tempfile
import time
import types

import numpy as np

HOME = tempfile.mkdtemp()
TRANS = tempfile.mkdtemp()
os.environ["VOICELY_HOME"] = HOME
os.environ["VOICELY_TRANSCRIPTS"] = TRANS
os.environ.pop("VOICELY_PROVIDER", None)
from voicely import app, store  # noqa: E402


def fake_soundcard(broken=(), die_on=(), die_after=None):
    """A soundcard module whose devices fail at context entry when named in `broken`,
    and whose recorders of devices named in `die_on` raise after `die_after` good calls."""
    sc = types.ModuleType("soundcard")

    class Recorder:
        def __init__(self, broken, die_after):
            self.broken, self.die_after, self.n = broken, die_after, 0

        def __enter__(self):
            if self.broken:
                raise RuntimeError("device is busy")
            return self

        def __exit__(self, *exc):
            pass

        def record(self, numframes):
            if self.die_after is not None and self.n >= self.die_after:
                raise RuntimeError("device was unplugged")
            self.n += 1
            time.sleep(0.01)
            return np.zeros((numframes, 1), np.float32)

    class Speaker:
        name = "Fake speakers"

        def player(self, samplerate, channels):
            class Player:
                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    pass

                def play(self, data):
                    time.sleep(0.01)

            return Player()

    class Device:
        def __init__(self, broken, die_after=None):
            self.rec = Recorder(broken, die_after)

        def recorder(self, samplerate, channels, blocksize):
            return self.rec

    sc.default_microphone = lambda: Device("mic" in broken)
    sc.get_microphone = lambda id, include_loopback: Device("system" in broken, die_after if "system" in die_on else None)
    sc.default_speaker = lambda: Speaker()
    return sc


calls = store.BASE / "calls"

# Both devices broken: no call recording at all, and no half-made folder left behind.
sys.modules["soundcard"] = fake_soundcard(broken=("mic", "system"))
try:
    app.CallRecording()
    raise SystemExit("CallRecording accepted a call with no working device")
except RuntimeError as err:
    assert "neither the microphone nor the system audio" in str(err)
assert not calls.exists() or list(calls.iterdir()) == [], "an empty call folder was left"

# Both devices fine: nothing is lost, both tracks are written.
sys.modules["soundcard"] = fake_soundcard()
rec = app.CallRecording()
time.sleep(0.2)
assert rec.lost() == []
folder = rec.stop()
assert (folder / "mic.wav").exists() and (folder / "system.wav").exists()

# Broken microphone: recording continues without it and lost() names it.
sys.modules["soundcard"] = fake_soundcard(broken=("mic",))
rec = app.CallRecording()
assert rec.lost() == ["microphone"]
rec.stop()

# The tray message names the track it is missing.
notes = []
def make_app():
    """An App shell with just enough of Tk for toggle_call/_watch_call."""
    a = app.App.__new__(app.App)  # the toggle only, no Tk window
    a.call = None
    a.notify = notes.append
    a.refresh = lambda: None
    a.after_calls = []
    a.root = types.SimpleNamespace(after=lambda ms, fn: a.after_calls.append((ms, fn)))
    a.icon = types.SimpleNamespace(title="Voicely")
    return a


a = make_app()
app.engine.models_ready = lambda *args: True

sys.modules["soundcard"] = fake_soundcard(broken=("mic",))
notes.clear()
a.toggle_call()
assert a.call is not None and any("microphone" in n for n in notes), notes
a.call.stop()
a.call = None

# Both broken: the message says the recording could not start.
sys.modules["soundcard"] = fake_soundcard(broken=("mic", "system"))
notes.clear()
a.toggle_call()
assert a.call is None and notes and notes[0].startswith("Could not start call recording"), notes

# A track that dies mid-call: the icon title carries the timer, the loss is announced exactly once.
b = make_app()
sys.modules["soundcard"] = fake_soundcard(die_on=("system",), die_after=3)
notes.clear()
b.toggle_call()
assert b.call is not None
assert "recording call" in b.icon.title and "00:00" in b.icon.title, b.icon.title
assert (1000, b._watch_call) in b.after_calls, b.after_calls
b.call.system.join(timeout=5)
notes.clear()
b._watch_call()
b._watch_call()
warns = [n for n in notes if "system audio" in n]
assert len(warns) == 1 and warns[0] == "The system audio stopped recording. The call goes on without it.", notes
b.call.stop()
b.call = None
b.after_calls.clear()
b._watch_call()
assert b.icon.title == "Voicely" and b.after_calls == [], (b.icon.title, b.after_calls)

shutil.rmtree(HOME, ignore_errors=True)
shutil.rmtree(TRANS, ignore_errors=True)

print("ok")