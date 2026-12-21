"""Phrase-by-phrase transcription: every dictation is cut at pauses, phrases decode while you speak.
Run: python tests/test_dictation.py"""
import gc
import os
import tempfile
import threading
import weakref

import numpy as np

os.environ["VOICELY_HOME"] = tempfile.mkdtemp()
from voicely import engine  # noqa: E402

SR = engine.SR


class Front:
    def __init__(self, start, samples):
        self.start, self.samples = start, samples


class EnergyVad:
    """The sherpa-onnx VoiceActivityDetector interface over a plain energy gate: a pause is 0.4 s of zeros."""
    def __init__(self):
        self.pos, self.run_start, self.silence, self.buf, self.out = 0, None, 0, [], []

    def accept_waveform(self, x):
        for v in np.asarray(x):
            if v != 0:
                if self.run_start is None:
                    self.run_start, self.buf = self.pos, []
                self.buf.append(v)
                self.silence = 0
            elif self.run_start is not None:
                self.silence += 1
                if self.silence >= 0.4 * SR:
                    self._emit()
            self.pos += 1

    def _emit(self):
        self.out.append(Front(self.run_start, np.array(self.buf, np.float32)))
        self.run_start = None

    def flush(self):
        if self.run_start is not None:
            self._emit()

    def empty(self):
        return not self.out

    @property
    def front(self):
        return self.out[0]

    def pop(self):
        self.out.pop(0)


engine.new_vad = EnergyVad
speech, pause = np.full(SR, 0.1, np.float32), np.zeros(SR, np.float32)


class FakeEngine(engine.Engine):
    def __init__(self, fail=False):
        super().__init__()
        self.decoded, self.first, self.fail = [], threading.Event(), fail

    def decode(self, offset, chunk, before=None, after=None):
        if self.fail:
            raise RuntimeError("decoder crashed")
        self.decoded.append((round(offset, 2), round(len(chunk) / SR, 2)))
        self.context.append((round(len(before) / SR, 2), round(len(after) / SR, 2)))
        self.first.set()
        return [{"start": offset, "end": offset + len(chunk) / SR, "text": self.texts.pop(0) if self.texts
                 else f"phrase{len(self.decoded)}", "words": []}]

    context, texts = None, None

    def reset(self):
        self.context, self.texts = [], []
        return self


# A short clip with a pause is no longer decoded whole: a language switch after the pause used to vanish.
e = FakeEngine()
chunks = list(e._chunks(np.concatenate([pause, speech, pause, speech, pause])))
assert [(round(o, 2), round(len(c) / SR, 2)) for o, c in chunks] == [(0.8, 1.4), (2.8, 1.4)]  # 0.2 s kept around

# Silence the VAD calls nothing still yields a short clip whole, so a quiet "да" is not lost.
quiet = np.full(SR, 0.0, np.float32)
assert [len(c) for _, c in e._chunks(quiet)] == [SR]
assert list(e._chunks(np.zeros(30 * SR, np.float32))) == []  # but long silence is just silence

# While recording: the first phrase is decoded before the hotkey is pressed again, once a second of what
# follows it is recorded too: each phrase is heard with up to 2 s before it and 1 s after it as context,
# so a sentence cut by a pause neither ends nor starts anew at the cut.
e = FakeEngine().reset()
d = engine.Dictation(e)
for block in np.split(np.concatenate([pause, speech, pause]), 60):  # 50 ms blocks, as Capture delivers them
    d.accept(block)
assert not e.first.wait(0.3), "decoded before the context after the phrase was recorded"
d.accept(pause)
assert e.first.wait(5), "the first phrase waited for the end of the recording"
d.accept(speech)
segments = d.finish()
assert [s["text"] for s in segments] == ["phrase1", "phrase2"]
assert e.decoded == [(0.8, 1.4), (3.8, 1.2)]
assert e.context == [(0.8, 1.0), (2.0, 0.0)]  # at the stop the last phrase has nothing after it

# Phrases are joined as one text: after a finished sentence the next phrase starts with a capital letter.
e = FakeEngine().reset()
e.texts = ["Основная проблема в видеопамяти.", "она у меня зафиксирована", "и поменять её нельзя"]
d = engine.Dictation(e)
d.accept(np.concatenate([speech, pause, pause, speech, pause, pause, speech]))
assert [s["text"] for s in d.finish()] == ["Основная проблема в видеопамяти.", "Она у меня зафиксирована",
                                           "и поменять её нельзя"]

# Every phrase gets exactly half a second of trailing silence, on any device. Padding to whole seconds on
# CUDA (to reuse cuDNN's tuned kernels) changed words mid-phrase: the encoder attends to the whole input.
class Stream:
    def __init__(self, asr):
        self.asr, self.result = asr, type("R", (), {"timestamps": [], "text": "x", "tokens": []})()

    def accept_waveform(self, sr, x):
        self.asr.lengths.append(len(x))


class Asr:
    lengths = []

    def create_stream(self):
        return Stream(self)

    def decode_stream(self, s):
        pass


e, asr = engine.Engine(), Asr()
e.provider = "cuda"
e._decode(asr, 0.0, np.zeros(int(4.3 * SR), np.float32))
e.provider = "cpu"
e._decode(asr, 0.0, np.zeros(int(4.3 * SR), np.float32))
assert asr.lengths == [int(4.3 * SR) + SR // 2] * 2

# A failed dictation must not keep the model alive: its error's traceback held the decoder's frame, and
# with it the recognizer, so the idle unload freed nothing and 3.4 GB stayed in VRAM.
class Model:
    pass


class LeakyEngine(engine.Engine):
    def __init__(self):
        super().__init__()
        self.model = Model()

    def decode(self, offset, chunk, before=None, after=None):
        model = self.model  # noqa: F841  (a decoding frame holds the recognizer, as Engine._decode does)
        raise RuntimeError("CUBLAS failure 7")


gc.disable()  # a quiet tray process: the cyclic collector may not run for a long time
e = LeakyEngine()
model_ref = weakref.ref(e.model)
d = engine.Dictation(e)
d.accept(np.concatenate([speech, pause]))
try:
    d.finish()
except RuntimeError:
    pass
e.model = None  # what the idle watcher does
assert model_ref() is None, "a failed dictation kept the model alive"
gc.enable()

# A failing decoder surfaces at finish, where the app keeps the audio and reports it.
d = engine.Dictation(FakeEngine(fail=True))
d.accept(np.concatenate([speech, pause]))
try:
    d.finish()
    raise SystemExit("the decoder error was swallowed")
except RuntimeError as err:
    assert "decoder crashed" in str(err)
print("ok")
