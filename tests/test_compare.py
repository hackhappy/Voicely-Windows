"""Model comparison: error rates, differing words, the run loop and the report. Run: python tests/test_compare.py"""
import numpy as np

from voicely import compare

# Error rates ignore case, punctuation and ё/е: only another word is an error.
assert compare.error_rate("Ёжик в тумане.", "ежик, в Тумане") == 0
assert compare.error_rate("закрой тикет в jira", "закрой тикет в джира") == 0.25
assert compare.error_rate("a b c d", "a c d") == 0.25  # a deletion
assert compare.error_rate("a b", "a b c d") == 1.0  # insertions count too
assert abs(compare.error_rate("кот", "кит", chars=True) - 1 / 3) < 1e-9
assert compare.error_rate("", "") == 0 and compare.error_rate("", "лишнее") == 1.0

# Words differing from at least one other transcript, merged into spans like Lab's window.
texts = ["Закрой тикет в Jira.", "закрой тикет в джира", "Закрой тикет, в Jira"]
spans = compare.differing(texts)
assert spans[0] == [(15, 19)] and texts[0][15:19] == "Jira"  # differs from the second text
assert texts[1][slice(*spans[1][0])] == "джира"
assert compare.differing(["a b c", "a x y c"])[1] == [(2, 5)]  # "x y": one span, not two
assert compare.bold("a x y c", [(2, 5)]) == "a **x y** c"
assert compare.differing(["same", "Same."]) == [[], []]


class FakeEngine:
    """Speaks the Engine interface the comparison uses; the clock advances by fixed steps."""
    def __init__(self, now):
        self.model_id, self.loaded, self.now, self.provider = "b", "b", now, "cpu"
        self.texts = {"a": "привет мир", "b": "привет мор", "broken": None}

    def is_loaded(self, model_id):
        return self.loaded == model_id

    def load(self):
        self.now[0] += 2.0
        self.loaded = self.model_id
        self.provider = "cuda" if self.model_id == "a" else "cpu"

    def transcribe(self, samples):
        self.now[0] += len(samples) / 16000 / 10  # ten times faster than real time
        text = self.texts[self.model_id]
        if text is None:
            raise RuntimeError("model file is corrupt")
        return [{"start": 0, "end": 1, "text": text, "words": []}]


now = [0.0]
eng = FakeEngine(now)
clips = [compare.Clip("one.wav", np.zeros(32000, np.float32), "привет мир"),
         compare.Clip("two.wav", np.zeros(16000, np.float32), None)]
results = compare.run(eng, ["b", "a", "broken"], clips, clock=lambda: now[0])
assert eng.model_id == "b"  # the engine goes back to the model it had
b, a, broken = results
assert b.load is None and a.load == 2.0  # an already loaded model has no load time
assert a.seconds == [0.2, 0.1] and abs(a.speed - 10) < 1e-9
assert a.texts == ["привет мир", "привет мир"] and a.wer == 0 and b.wer == 0.5  # only clips with a reference count
assert broken.error == "model file is corrupt" and broken.texts == []

report = compare.render(results, clips, {"a": "Model A", "b": "Model B", "broken": "Broken"}, current="b",
                        header="Provider: cpu")
assert "Provider: cpu" in report
assert a.device == "cuda" and b.device == "cpu"  # where each model really ran
assert "| Model B (current) | cpu | — | 0.3 | 10.0× | 50.0% |" in report
assert "| Model A | cuda | 2.0 |" in report
assert "| Broken | failed: model file is corrupt |" in report
assert "## one.wav · 2.0 s" in report and "Reference: привет мир" in report
assert "привет **мор**" in report and "привет **мир**" in report  # each side's differing word in bold
print("ok")
