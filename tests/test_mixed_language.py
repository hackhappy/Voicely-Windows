"""Regression: Russian -> English -> Russian in one short dictation, through the real Parakeet models.
Decoded whole, Parakeet Ultra dropped the English sentence. The clip is synthesized with the Windows voices
(Pavel, David); models are read from VOICELY_TEST_MODELS or ~/.voicely/models and never modified.
Run: python tests/test_mixed_language.py   (prints "skipped: ..." when voices or models are missing)"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

os.environ["VOICELY_HOME"] = tempfile.mkdtemp()
from voicely import engine  # noqa: E402

PHRASES = [("Microsoft Pavel", "Давай обсудим план на завтра."),
           ("Microsoft David Desktop", "Please update the release notes before the deploy."),
           ("Microsoft Pavel", "После этого закроем задачу.")]
SAY = r"""
param($out, $voice, $text)
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice($voice)
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, 'Sixteen', 'Mono')
$s.SetOutputToWaveFile($out, $fmt); $s.Speak($text); $s.Dispose()
"""


def skip(why):
    print(f"skipped: {why}")
    sys.exit(0)


models = Path(os.environ.get("VOICELY_TEST_MODELS") or Path.home() / ".voicely" / "models")
engine.MODELS, engine.VAD = models, models / "silero_vad.onnx"
engine.ensure_models = lambda *a, **k: None  # never download from a test
if not engine.VAD.exists():
    skip(f"no Silero VAD in {models}")

tmp = Path(os.environ["VOICELY_HOME"])
script = tmp / "say.ps1"
script.write_text(SAY, "utf-8-sig")
gap, parts = np.zeros(int(0.6 * engine.SR), np.float32), []
for i, (voice, text) in enumerate(PHRASES):
    wav = tmp / f"{i}.wav"
    try:
        r = subprocess.run(["pwsh", "-NoProfile", "-File", str(script), str(wav), voice, text], capture_output=True)
    except FileNotFoundError:
        skip("PowerShell 7 (pwsh) not installed")
    if r.returncode or not wav.exists():
        skip(f"Windows voice {voice} unavailable")
    parts += [sf.read(wav, dtype="float32")[0], gap]
clip = np.concatenate([gap, *parts])
assert len(clip) < engine.MAX_DIRECT_SECONDS * engine.SR  # short enough to have been decoded whole before

tested = 0
for model_id in ("parakeet-ultra", "parakeet-tdt-0.6b-v3"):
    if not engine.model_ready(model_id):
        continue
    e = engine.Engine()
    e.model_id = model_id
    text = " ".join(s["text"] for s in e.transcribe(clip)).lower()
    print(f"{model_id}: {text}")
    assert "release notes" in text, f"{model_id} lost the English sentence"
    assert "завтра" in text and "закроем" in text, f"{model_id} lost a Russian sentence"
    tested += 1
if not tested:
    skip(f"no Parakeet model in {models}")
print("ok")
