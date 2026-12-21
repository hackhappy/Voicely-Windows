"""Evals: fixed dictation cases with pass/fail checks, run over the downloaded models (`voicely eval`).

The cases live in eval_cases.json: Russian with Jira terms, language switches, plain speech, a long
dictation and edge cases. Spoken ones are synthesized once with the Windows voices and cached in
~/.voicely/evals; silence and noise are generated. Your own recordings join with --clips (a .txt with
the same name is the reference), scored by WER: the Windows voices are not your voice.
"""
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import compare, engine

SR = engine.SR
CASES = json.loads(Path(__file__).with_name("eval_cases.json").read_text("utf-8"))
VOICES = {"ru-f": "Microsoft Irina Desktop", "ru-m": "Microsoft Pavel",
          "en-m": "Microsoft David Desktop", "en-f": "Microsoft Zira Desktop"}
SAY = r"""
param($jobs)
Add-Type -AssemblyName System.Speech
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, 'Sixteen', 'Mono')
foreach ($j in (Get-Content $jobs -Raw -Encoding UTF8 | ConvertFrom-Json)) {
    $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $s.SelectVoice($j.voice); $s.SetOutputToWaveFile($j.out, $fmt); $s.Speak($j.text); $s.Dispose()
}
"""


def _norm(text):
    return " ".join(key for key, *_ in compare._words(text))  # lower case, ё as е, words only


def reference(case):
    return " ".join(text for _, text in case.get("parts", []))


def check(case, text):
    """The checks this text fails; an empty list is a pass."""
    heard, fails = _norm(text), []
    for expected in case.get("contains", []):
        if f" {_norm(expected)} " not in f" {heard} ":
            fails.append(f"missing «{expected}»")
    if case.get("empty") and heard:
        fails.append("expected silence, got text")
    if case.get("not_empty") and not heard:
        fails.append("expected text, got nothing")
    if "wer_max" in case and reference(case):
        wer = compare.error_rate(reference(case), text)
        if wer > case["wer_max"]:
            fails.append(f"WER {wer:.0%} > {case['wer_max']:.0%}")
    return fails


def terms_hit(case, text):
    """How many of the case's English terms came out spelled as terms (Latin letters)."""
    heard = f" {_norm(text)} "
    return sum(f" {_norm(term)} " in heard for term in case.get("terms", []))


def audio(case, cache=None):
    """16 kHz float32 for a case: generated silence or noise, or Windows voices with pauses between parts."""
    if "silence" in case:
        return np.zeros(int(case["silence"] * SR), np.float32)
    if "noise" in case:
        seed = int(hashlib.sha256(case["id"].encode()).hexdigest()[:8], 16)
        return (np.random.default_rng(seed).standard_normal(int(case["noise"] * SR)) * 0.003).astype(np.float32)
    import soundfile as sf

    cache = Path(cache or engine.HOME / "evals")
    key = hashlib.sha256(json.dumps([case["parts"], case.get("gap")], ensure_ascii=False).encode()).hexdigest()[:10]
    wav = cache / f"{case['id']}-{key}.wav"
    if not wav.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            outs = [Path(tmp) / f"{i}.wav" for i in range(len(case["parts"]))]
            _say([(VOICES[v], text, out) for (v, text), out in zip(case["parts"], outs)], Path(tmp))
            gap = np.zeros(int(case.get("gap", 0.6) * SR), np.float32)
            pieces = [gap]
            for out in outs:
                pieces += [sf.read(out, dtype="float32")[0], gap]
            sf.write(wav, np.concatenate(pieces), SR, subtype="PCM_16")
    return sf.read(wav, dtype="float32")[0]


def _say(jobs, tmp):
    (tmp / "jobs.json").write_text(json.dumps([{"voice": v, "text": t, "out": str(o)} for v, t, o in jobs],
                                              ensure_ascii=False), "utf-8")
    (tmp / "say.ps1").write_text(SAY, "utf-8-sig")
    for shell in ("pwsh", "powershell"):  # PowerShell 7, else the Windows PowerShell every Windows has
        try:
            r = subprocess.run([shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(tmp / "say.ps1"),
                                str(tmp / "jobs.json")], capture_output=True, text=True,
                               creationflags=subprocess.CREATE_NO_WINDOW)
        except FileNotFoundError:
            continue
        if r.returncode == 0 and all(Path(o).exists() for *_, o in jobs):
            return
        raise RuntimeError(f"Windows voices failed: {(r.stderr or r.stdout).strip()[:300]}")
    raise RuntimeError("PowerShell not found")


def own_clips(folder):
    return compare.clips_from([folder])


def run(eng, models, cases=None, clips=(), progress=lambda _: None):
    """-> (markdown report, number of failed checks). Every model hears every case as a dictation."""
    cases = CASES if cases is None else cases
    progress("Preparing the eval audio…")
    all_clips = [compare.Clip(c["id"], audio(c), reference(c) or None) for c in cases] + list(clips)
    results = compare.run(eng, models, all_clips, progress=progress)
    names = {m: engine.CATALOG[m]["name"] for m in engine.CATALOG}
    ok = [r for r in results if not r.error]
    verdicts = {r.model: [check(c, t) for c, t in zip(cases, r.texts)] for r in ok}
    failed = sum(bool(f) for v in verdicts.values() for f in v)
    termed = [c for c in cases if c.get("terms")]
    words = sum(len(c["terms"]) for c in termed)

    lines = ["# Voicely eval", "", eng.runtime() if hasattr(eng, "runtime") else "",
             f"Vocabulary: {len(engine.vocabulary())} term(s) from vocabulary.txt", "",
             "| Model | Device | Passed | WER | English terms | Speed |", "|---|---|---|---|---|---|"]
    for r in results:
        if r.error:
            lines.append(f"| {names.get(r.model, r.model)} | failed: {r.error} | | | | |")
            continue
        passed = sum(not f for f in verdicts[r.model])
        hits = sum(terms_hit(c, t) for c, t in zip(cases, r.texts) if c.get("terms"))
        wer = "—" if r.wer is None else f"{r.wer:.1%}"
        speed = "—" if r.speed is None else f"{r.speed:.1f}×"
        lines.append(f"| {names.get(r.model, r.model)} | {r.device} | {passed}/{len(cases)} | {wer} | "
                     f"{f'{hits}/{words}' if words else '—'} | {speed} |")
    lines += ["", "WER over the cases and clips with a reference. English terms: how many came out in Latin letters.",
              "", "| Case | What it checks | " + " | ".join(names.get(r.model, r.model) for r in ok) + " |",
              "|---|---|" + "---|" * len(ok)]
    for i, c in enumerate(cases):
        cells = ["✓" if not verdicts[r.model][i] else "✗ " + "; ".join(verdicts[r.model][i]) for r in ok]
        lines.append(f"| {c['id']} | {c['what']} | " + " | ".join(cells) + " |")
    details = compare.render(results, all_clips, names, current=getattr(eng, "wanted", None))
    return "\n".join(lines) + "\n\n" + details.split("\n", 1)[1].replace("\n## ", "\n### "), failed
