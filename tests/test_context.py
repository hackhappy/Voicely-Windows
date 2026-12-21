"""A phrase decoded with its neighbours as context keeps only its own words, placed by their timestamps.
Run: python tests/test_context.py"""
import os
import tempfile
import types

import numpy as np

os.environ["VOICELY_HOME"] = tempfile.mkdtemp()
from voicely import engine  # noqa: E402

SR = engine.SR


class Asr:
    """Hears what it is told: (token, start second) over whatever audio it gets."""
    def __init__(self, tokens):
        self.tokens, self.heard = tokens, []

    def create_stream(self):
        asr = self

        class Stream:
            def accept_waveform(self, sr, x):
                asr.heard.append(len(x))
        s = Stream()
        s.result = types.SimpleNamespace(tokens=[t for t, _ in self.tokens], timestamps=[s_ for _, s_ in self.tokens],
                                         text="".join(t for t, _ in self.tokens).replace("▁", " ").strip())
        return s

    def decode_stream(self, s):
        pass


e = engine.Engine()
e._loaded = "parakeet-ultra"
before, chunk, after = np.zeros(2 * SR, np.float32), np.zeros(3 * SR, np.float32), np.zeros(SR, np.float32)
# 2 s of the previous phrase, 3 s of this one, 1 s of the next: words at 1.0 (before), 2.3 and 3.5 (ours), 5.4 (after)
asr = Asr([("▁видео", 1.0), ("памяти", 1.2), ("▁она", 2.3), ("▁у", 3.5), ("▁меня", 3.7), ("▁зафикс", 5.4)])
segs = e._decode(asr, 10.0, chunk, before, after)
assert asr.heard == [len(before) + len(chunk) + len(after) + SR // 2]  # one pass over the whole window
assert [s["text"] for s in segs] == ["она у меня"]
assert [w["s"] for w in segs[0]["words"]] == [10.3, 11.5, 11.7]  # offsets into the recording, not the window

# A word starting inside the phrase keeps all its pieces, even those past the boundary.
asr = Asr([("▁она", 2.5), ("▁зафикси", 4.7), ("рована", 5.1), ("▁и", 5.3)])
assert [s["text"] for s in e._decode(asr, 0.0, chunk, before, after)] == ["она зафиксирована"]

# Without context nothing is filtered, as before.
asr = Asr([("▁да", 0.3)])
assert [s["text"] for s in e._decode(asr, 0.0, chunk)] == ["да"]

# Models without token times (Whisper, Qwen3-ASR, Omnilingual) never get context: it could not be cut away.
assert engine.uses_context("parakeet-ultra") and engine.uses_context("gigaam-v3-ru")
assert not any(engine.uses_context(m) for m in ("whisper-turbo", "qwen3-asr-0.6b", "omnilingual-1b"))


# transcribe() hands every phrase up to 2 s before and 1 s after it from the recording.
class Recorder(engine.Engine):
    seen = []

    def _recognizer(self):
        self._loaded, self.provider = "parakeet-ultra", "cpu"
        return None

    def _chunks(self, samples):
        yield 0.5, samples[int(0.5 * SR):int(1.5 * SR)]
        yield 4.0, samples[4 * SR:6 * SR]

    def _decode(self, asr, offset, chunk, before=None, after=None):
        self.seen.append((offset, len(before) / SR, len(after) / SR))
        return []


Recorder().transcribe(np.zeros(7 * SR, np.float32))
assert Recorder.seen == [(0.5, 0.5, 1.0), (4.0, 2.0, 1.0)]
print("ok")
