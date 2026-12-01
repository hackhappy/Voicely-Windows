"""The downloaded speech models side by side on the same audio — Voicely Lab's model comparison.

Each model hears the audio exactly as in a dictation; the report gives load and transcription time,
speed against real time, the error rate where a reference text exists, and every model's text with
the words other models heard differently in bold. Nothing is downloaded: missing models are skipped.
"""
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

SR = 16000
AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".mp4", ".mov", ".mkv", ".webm", ".ogg", ".opus", ".flac", ".aac", ".wma"}


@dataclass
class Clip:
    name: str
    samples: object  # 16 kHz float32
    reference: str | None = None

    @property
    def duration(self):
        return len(self.samples) / SR


def clips_from(paths):
    """Audio files, or folders of them, as clips; a .txt with the same name is the reference text."""
    from .engine import load_audio

    files = []
    for p in map(Path, paths):
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in AUDIO_SUFFIXES) if p.is_dir() else [p]
    clips = []
    for f in files:
        ref = f.with_suffix(".txt")
        clips.append(Clip(f.name, load_audio(f), ref.read_text("utf-8").strip() if ref.exists() else None))
    return clips


@dataclass
class Result:
    model: str
    device: str | None = None  # where it really ran: "cpu" or "cuda"
    load: float | None = None  # None: it was already in memory
    seconds: list = field(default_factory=list)
    texts: list = field(default_factory=list)
    error: str | None = None
    wer: float | None = None
    cer: float | None = None
    speed: float | None = None


def _words(text):
    """(key, start, end) per word: letters and digits, lower case, ё as е."""
    return [(m.group().lower().replace("ё", "е"), m.start(), m.end()) for m in re.finditer(r"\w+", text)]


def _distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def _units(text, chars):
    keys = [k for k, *_ in _words(text)]
    return list(" ".join(keys)) if chars else keys


def error_rate(reference, hypothesis, chars=False):
    """Word (or character) error rate; punctuation, case and ё/е are not errors."""
    ref, hyp = _units(reference, chars), _units(hypothesis, chars)
    return _distance(ref, hyp) / len(ref) if ref else float(bool(hyp))


def _common(a, b):
    """Indices of `a` on one longest common subsequence with `b`."""
    n, m = len(a), len(b)
    suffix = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            suffix[i][j] = suffix[i + 1][j + 1] + 1 if a[i] == b[j] else max(suffix[i + 1][j], suffix[i][j + 1])
    common, i, j = set(), 0, 0
    while i < n and j < m:
        if a[i] == b[j]:
            common.add(i)
            i, j = i + 1, j + 1
        elif suffix[i + 1][j] >= suffix[i][j + 1]:
            i += 1
        else:
            j += 1
    return common


def differing(texts):
    """Per text, (start, end) spans of words missing from at least one other text's common sequence."""
    words = [_words(t) for t in texts]
    keys = [[k for k, *_ in w] for w in words]
    out = []
    for i, text in enumerate(texts):
        odd = set()
        for j in range(len(texts)):
            if j != i:
                common = _common(keys[i], keys[j])
                odd |= {k for k in range(len(keys[i])) if k not in common}
        spans = []
        for k in sorted(odd):
            _, start, end = words[i][k]
            if spans and not text[spans[-1][1]:start].strip():  # neighbours separated by spaces only
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((start, end))
        out.append(spans)
    return out


def bold(text, spans):
    for start, end in reversed(spans):
        text = f"{text[:start]}**{text[start:end]}**{text[end:]}"
    return text


def run(engine, model_ids, clips, clock=time.perf_counter, progress=lambda _: None):
    """Every model over every clip, one model in memory at a time; the engine gets its model back."""
    original, results = engine.model_id, []
    try:
        for model_id in model_ids:
            r = Result(model_id)
            results.append(r)
            progress(f"Comparing: {model_id}")
            engine.model_id = model_id
            try:
                if not engine.is_loaded(model_id):
                    t = clock()
                    engine.load()
                    r.load = round(clock() - t, 3)
                r.device = engine.provider
                for clip in clips:
                    t = clock()
                    segments = engine.transcribe(clip.samples)
                    r.seconds.append(round(clock() - t, 3))
                    r.texts.append(" ".join(s["text"] for s in segments).strip())
            except Exception as e:
                r.error, r.seconds, r.texts = str(e) or type(e).__name__, [], []
                continue
            spent = sum(r.seconds)
            r.speed = sum(c.duration for c in clips) / spent if spent > 0 else None
            scored = [(c.reference, t) for c, t in zip(clips, r.texts) if c.reference]
            if scored:
                for attr, chars in (("wer", False), ("cer", True)):
                    edits = sum(error_rate(ref, hyp, chars) * len(_units(ref, chars)) for ref, hyp in scored)
                    setattr(r, attr, edits / max(1, sum(len(_units(ref, chars)) for ref, _ in scored)))
    finally:
        engine.model_id = original
    return results


def _cell(text):
    return text.replace("|", "\\|").replace("\n", " ") or "(no speech)"


def _pct(x):
    return "—" if x is None else f"{x * 100:.1f}%"


def render(results, clips, names, current=None, header=""):
    """Markdown report: a summary row per model, then each clip with every model's text."""
    total = sum(c.duration for c in clips)
    lines = [f"# Model comparison · {datetime.now():%Y-%m-%d %H:%M}", ""]
    if header:
        lines += [header, ""]
    lines += [f"{len(clips)} clip(s), {total:.1f} s of audio. Speed is how many times faster than real time.", "",
              "| Model | Device | Load, s | Transcribe, s | Speed | WER | CER |", "|---|---|---|---|---|---|---|"]
    for r in results:
        name = names.get(r.model, r.model) + (" (current)" if r.model == current else "")
        if r.error:
            lines.append(f"| {name} | failed: {_cell(r.error)} | | | | | |")
        else:
            load = "—" if r.load is None else f"{r.load:.1f}"
            speed = "—" if r.speed is None else f"{r.speed:.1f}×"
            lines.append(f"| {name} | {r.device or '—'} | {load} | {sum(r.seconds):.1f} | {speed} | {_pct(r.wer)} | "
                         f"{_pct(r.cer)} |")
    ok = [r for r in results if not r.error]
    for i, clip in enumerate(clips):
        lines += ["", f"## {clip.name} · {clip.duration:.1f} s", ""]
        if clip.reference:
            lines += [f"Reference: {clip.reference}", ""]
        lines += ["| Model | s | Text |", "|---|---|---|"]
        texts = [r.texts[i] for r in ok]
        for r, text, spans in zip(ok, texts, differing(texts)):
            lines.append(f"| {names.get(r.model, r.model)} | {r.seconds[i]:.2f} | {_cell(bold(text, spans))} |")
    return "\n".join(lines) + "\n"
