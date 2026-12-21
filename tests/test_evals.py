"""Evals: the case list, the checks, the generated audio and the report. Run: python tests/test_evals.py"""
import os
import tempfile
from pathlib import Path

import numpy as np

os.environ["VOICELY_HOME"] = tempfile.mkdtemp()
from voicely import evals  # noqa: E402

# Every case says what it checks and has audio and something to judge it by.
ids = [c["id"] for c in evals.CASES]
assert len(ids) == len(set(ids))
for c in evals.CASES:
    assert c["what"] and c["category"], c["id"]
    assert ("parts" in c) + ("silence" in c) + ("noise" in c) == 1, c["id"]
    assert {"contains", "empty", "not_empty", "wer_max"} & c.keys(), c["id"]
    assert all(voice in evals.VOICES for voice, _ in c.get("parts", [])), c["id"]
assert {c["category"] for c in evals.CASES} >= {"Russian + Jira terms", "Language switch", "Edge cases"}

case = {"parts": [["ru-m", "Давай обсудим план на завтра."], ["en-m", "Please update the release notes."]],
        "contains": ["завтра", "release notes"], "wer_max": 0.3}
assert evals.reference(case) == "Давай обсудим план на завтра. Please update the release notes."
assert evals.check(case, "Давай обсудим план на завтра. Please update the release notes.") == []
assert evals.check(case, "Давай обсудим план на завтра.") == ["missing «release notes»", "WER 50% > 30%"]
assert evals.check({"contains": ["отчет"]}, "Отправь отчёт.") == []  # ё and case don't matter
assert evals.check({"empty": True}, "") == [] and evals.check({"empty": True}, "Just it.") == ["expected silence, got text"]
assert evals.check({"not_empty": True}, " ") == ["expected text, got nothing"]
assert evals.terms_hit({"terms": ["Jira", "story points", "PR"]}, "Закрой тикет в Jira, подними стори поинтс, сделай pr") == 2

# Silence and noise are generated, quiet and repeatable; spoken cases need the Windows voices.
silence, noise = evals.audio({"id": "s", "silence": 2}), evals.audio({"id": "n", "noise": 2})
assert len(silence) == 2 * 16000 and not silence.any()
assert 0.001 < float(np.sqrt(np.mean(noise ** 2))) < 0.01
assert (noise == evals.audio({"id": "n", "noise": 2})).all()


class FakeEngine:
    model_id, provider = None, "cpu"

    def is_loaded(self, model_id):
        return True

    def transcribe(self, samples):
        heard = "Just it." if samples.any() else ""  # invents text on noise, like Whisper
        return [{"start": 0, "end": 1, "text": heard, "words": []}] if heard else []


cases = [c for c in evals.CASES if c["id"] in ("silence", "noise")]
report, failed = evals.run(FakeEngine(), ["whisper-turbo"], cases=cases)
assert failed == 1
assert "| Whisper Turbo | cpu | 1/2 |" in report
assert "| noise | quiet noise gives no invented text | ✗ expected silence, got text |" in report
assert "| silence | silence gives no text | ✓ |" in report

# Your own clips with a .txt reference join the report, scored by WER only.
own = Path(tempfile.mkdtemp())
import soundfile as sf  # noqa: E402

sf.write(own / "mine.wav", np.zeros(16000, np.float32), 16000)
(own / "mine.txt").write_text("тишина", "utf-8")
report, _ = evals.run(FakeEngine(), ["whisper-turbo"], cases=cases[:1], clips=evals.own_clips(own))
assert "mine.wav" in report and "Reference: тишина" in report
print("ok")
