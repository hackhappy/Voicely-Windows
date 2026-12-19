"""On-device speech engine: a choice of speech models + pyannote/WeSpeaker diarization via sherpa-onnx."""
import ctypes
import functools
import hashlib
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.request
from pathlib import Path

import numpy as np
import win32api

SR = 16000
# Not %LOCALAPPDATA%: MSIX-packaged apps (Claude Desktop launching `voicely mcp`) get a private copy of it.
HOME = Path(os.environ.get("VOICELY_HOME") or Path.home() / ".voicely")
MODELS = HOME / "models"
CONFIG = HOME / "config.json"
VOCABULARY = HOME / "vocabulary.txt"  # "Term: alias, alias*" lines: how to spell what the model misspells
HOTWORDS_SCORE = 1.5
SEGMENTATION = MODELS / "sherpa-onnx-pyannote-segmentation-3-0"
EMBEDDING = MODELS / "wespeaker_en_voxceleb_resnet34_LM.onnx"
VAD = MODELS / "silero_vad.onnx"

_REL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
SUPPORT = {  # shared by every speech model; target -> url, .tar.bz2 archives hold a folder named like the target
    VAD: _REL + "asr-models/silero_vad.onnx",
    EMBEDDING: _REL + "speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx",
    SEGMENTATION: _REL + "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
}
# Voicely Lab's line-up as far as sherpa-onnx builds exist; adding a model is a data change here.
CATALOG = {
    "parakeet-ultra": {
        "name": "Parakeet Ultra", "size": "~640 MB", "hint": "Most accurate Parakeet, 25 European languages",
        "dir": "parakeet-ultra-sherpa-onnx-int8",
        # A community conversion of moondream/parakeet-ultra: pinned to a revision and checked file by file.
        "base": "https://huggingface.co/Alexqwqw/parakeet-ultra-sherpa-onnx-int8/resolve/3e585661a664da28ff5d9293c5baaca22f930b8e/",
        "files": {
            "encoder.int8.onnx": "4ef28650a81a38bc05124745dcfe776ff2bca7ac1d6009893a0f87d64bdf8b43",
            "decoder.int8.onnx": "94373c6405c8149d1c9d1e9862514e0e3e88dab1c7de18fac9d5df9c6ba5efdd",
            "joiner.int8.onnx": "8a71aaccfdba3d451775507a889afd2257d2e754463fd81095a8c8f290f924c2",
            "tokens.txt": "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
        },
        # On CUDA: the sherpa-onnx author's fp32 export, ~4x faster on an RTX 4060 than the int8 build on the CPU.
        "gpu": {
            "dir": "sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra", "size": "~2.4 GB",
            "base": "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra/resolve/498006306bf134c16efde32386d42a9ee96005c9/",
            "encoder": "encoder.onnx", "decoder": "decoder.onnx", "joiner": "joiner.onnx",
            "files": {
                "encoder.onnx": "609ff3ce430c94f7404e31ef6f6c0704fc190c03af1542fc53121332c05b3ae2",
                "encoder.weights": "1209bc92c87a2f596767ae080aec04702d94a2a41eaba4cee5a89f69a9c22c12",
                "decoder.onnx": "b35bd094acefa4071a1eabe8680977429c30e9bfe4b3feb064a1fa880413852c",
                "joiner.onnx": "bc237a184a0cb925cf34e4e6b8f50dbe186c72a2fdf66d0b2ff7f72221ddcbce",
                "tokens.txt": "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
            },
        },
    },
    "parakeet-tdt-0.6b-v3": {
        "name": "Parakeet V3", "size": "~465 MB", "hint": "Fast, 25 European languages",
        "dir": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        "url": _REL + "asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
    },
    "gigaam-v3-ru": {
        "name": "GigaAM V3 RU", "size": "~160 MB", "hint": "Best and fastest in Russian, Russian only",
        "dir": "sherpa-onnx-nemo-transducer-punct-giga-am-v3-russian-2025-12-16",
        "url": _REL + "asr-models/sherpa-onnx-nemo-transducer-punct-giga-am-v3-russian-2025-12-16.tar.bz2",
        "decoder": "decoder.onnx", "joiner": "joiner.onnx",
    },
    "omnilingual-1b": {
        "name": "Omnilingual 1B", "size": "~750 MB", "hint": "1600 languages incl. Armenian, no punctuation",
        "dir": "sherpa-onnx-omnilingual-asr-1600-languages-1B-ctc-v2-int8-2026-02-05", "omnilingual": True,
        "url": _REL + "asr-models/sherpa-onnx-omnilingual-asr-1600-languages-1B-ctc-v2-int8-2026-02-05.tar.bz2",
    },
    "qwen3-asr-0.6b": {
        "name": "Qwen3-ASR 0.6B", "size": "~840 MB", "hint": "Experimental: 52 languages, takes the vocabulary as context",
        "dir": "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25", "qwen3": True,
        "url": _REL + "asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2",
    },
    "whisper-turbo": {
        "name": "Whisper Turbo", "size": "~540 MB", "hint": "Any language, slow on CPU, 2.5 GB RAM",
        "dir": "sherpa-onnx-whisper-turbo", "whisper": "turbo",
        "url": _REL + "asr-models/sherpa-onnx-whisper-turbo.tar.bz2",
    },
    "whisper-large-v3": {
        "name": "Whisper Large V3", "size": "~1 GB", "hint": "Any language, very slow on CPU, 4.3 GB RAM",
        "dir": "sherpa-onnx-whisper-large-v3", "whisper": "large-v3",
        "url": _REL + "asr-models/sherpa-onnx-whisper-large-v3.tar.bz2",
    },
}
DEFAULT_MODEL = "parakeet-ultra"
# Every recording is cut into phrases at pauses; a clip up to this length with no phrase found is decoded whole.
MAX_DIRECT_SECONDS = 25
VAD_WINDOW = 512  # samples per Silero VAD step
PAD_SECONDS = 0.2
# A phrase is heard with its neighbours, then only its own words are kept (by their timestamps): cut apart
# at a pause, a sentence otherwise got a period at the cut and a capital letter after it.
CONTEXT_BEFORE, CONTEXT_AFTER = 2.0, 1.0
WORD_TOLERANCE = 0.1  # seconds: token times come in 80 ms frames
THREADS = max(1, (os.cpu_count() or 2) // 2)
# A loaded Parakeet holds 0.7-1.6 GB of RAM (Whisper up to 4.3 GB), so it only stays while it is in use.
IDLE_UNLOAD_SECONDS = 300
BUSY_UNLOAD_SECONDS = 60  # grace period: back-to-back dictations in a game stay fast
WATCH_SECONDS = 15
RAM_BUSY_PERCENT = 85


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def read_config():
    try:
        return json.loads(CONFIG.read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def selected_model():
    model = read_config().get("model")
    return model if model in CATALOG else DEFAULT_MODEL


# ---------- where the models run ----------

PROVIDERS = ("auto", "cuda", "cpu")
# What onnxruntime's CUDA provider loads: CUDA 12 runtime, cuBLAS, cuFFT and cuDNN 9.
CUDA_DLLS = ("cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll", "cufft64_11.dll", "cudnn64_9.dll")


def provider_setting():
    """config.json "provider": auto | cuda | cpu; VOICELY_PROVIDER overrides it for benchmarks."""
    value = str(os.environ.get("VOICELY_PROVIDER") or read_config().get("provider") or "auto").lower()
    value = {"gpu": "cuda"}.get(value, value)
    return value if value in PROVIDERS else "auto"


def pick_provider(setting, cuda_build, cuda_error):
    """-> (provider, note for the log). A broken CUDA setup falls back to the CPU and never stops dictation."""
    if setting == "cpu":
        return "cpu", ""
    if not cuda_build:
        return "cpu", ("this sherpa-onnx is the CPU build; reinstall with install.ps1 -Cuda" if setting == "cuda" else "")
    if cuda_error:
        return "cpu", f"CUDA unavailable: {cuda_error}; using the CPU"
    return "cuda", ""


@functools.cache
def cuda_build():
    """The installed sherpa-onnx is the +cuda12.cudnn9 wheel (asked on every tray menu redraw, so cached)."""
    from importlib.metadata import version

    return "+cuda" in version("sherpa-onnx")


def _cuda_dirs():
    """bin folders of the nvidia-*-cu12 wheels (install.ps1 -Cuda) and of an installed CUDA 12 toolkit."""
    import importlib.util

    spec = importlib.util.find_spec("nvidia")
    dirs = [d for root in (spec.submodule_search_locations if spec else []) for d in Path(root).glob("*/bin")]
    dirs += [Path(v) / "bin" for k, v in sorted(os.environ.items()) if k.upper().startswith("CUDA_PATH_V12")]
    return [d for d in dirs if d.is_dir()]


_cuda = {}
_cuda_lock = threading.Lock()  # one thread probes; others wait, so DLL search order stays consistent


def cuda_error():
    """None when an NVIDIA GPU and every DLL the CUDA provider needs load; else what is missing. Checked once."""
    with _cuda_lock:
        if "error" in _cuda:
            return _cuda["error"]
        _cuda["error"] = error = _probe_cuda()
        return error


def _probe_cuda():
    try:
        nvcuda = ctypes.WinDLL("nvcuda.dll")
    except OSError:
        return "no NVIDIA driver"
    count, device, name = ctypes.c_int(), ctypes.c_int(), ctypes.create_string_buffer(256)
    if nvcuda.cuInit(0) or nvcuda.cuDeviceGetCount(ctypes.byref(count)) or count.value < 1:
        return "no CUDA GPU"
    if not nvcuda.cuDeviceGet(ctypes.byref(device), 0) and not nvcuda.cuDeviceGetName(name, 256, device):
        _cuda["device"] = name.value.decode(errors="replace")
    dirs = _cuda_dirs()
    for d in dirs:
        os.add_dll_directory(str(d))
    # cuDNN loads its sub-libraries by name at run time, through PATH.
    os.environ["PATH"] = os.pathsep.join([*map(str, dirs), os.environ.get("PATH", "")])
    for dll in CUDA_DLLS:
        try:
            ctypes.WinDLL(dll)
        except OSError:
            return f"{dll} not found"
    return None


def gpu_usable():
    """CUDA is selected (or auto), this is the CUDA build, and the GPU with its DLLs is there."""
    setting = provider_setting()
    return setting != "cpu" and cuda_build() and not cuda_error()


def variant(model_id, provider=None):
    """The catalogue entry whose files run: a model's fp32 "gpu" build on CUDA, else its int8 build."""
    model = CATALOG[model_id]
    if "gpu" in model and (provider or ("cuda" if gpu_usable() else "cpu")) == "cuda":
        return model["gpu"]
    return model


def download_size(model_id):
    return variant(model_id)["size"]


def model_dir(model_id, provider=None):
    return MODELS / variant(model_id, provider)["dir"]


def model_ready(model_id):
    return model_dir(model_id).exists()  # the folder takes its final name only when complete


def models_ready(model_id=None):
    return model_ready(model_id or selected_model()) and all(p.exists() for p in SUPPORT)


def _fetch(url, path, progress):
    name = url.rsplit("/", 1)[1]
    seen = [-1]

    def hook(blocks, block_size, total):
        pct = min(100, blocks * block_size * 100 // total) if total > 0 else 0
        if pct // 10 != seen[0]:
            seen[0] = pct // 10
            progress(f"Downloading {name}: {pct}%")

    urllib.request.urlretrieve(url, path, hook)


def _install(target, url, progress):
    """One file or .tar.bz2 archive; it takes its final name only when complete."""
    part = MODELS / (url.rsplit("/", 1)[1] + ".part")
    _fetch(url, part, progress)
    if url.endswith(".tar.bz2"):
        staging = MODELS / f".{target.name}.tmp"
        shutil.rmtree(staging, ignore_errors=True)
        with tarfile.open(part) as tar:
            tar.extractall(staging, filter="data")
        (staging / target.name).replace(target)
        shutil.rmtree(staging)
        part.unlink()
    else:
        part.replace(target)


def _install_files(target, base, files, progress):
    """Pinned single files into a folder. A wrong hash stops it, so nothing unverified is ever loaded."""
    staging = MODELS / f".{target.name}.tmp"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    for name, sha256 in files.items():
        _fetch(base + name, staging / name, progress)
        with open(staging / name, "rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != sha256:
            shutil.rmtree(staging, ignore_errors=True)
            raise RuntimeError(f"{name} failed the integrity check")
    staging.replace(target)


def ensure_models(model_id=None, progress=log):
    """Download whatever is missing for this speech model."""
    MODELS.mkdir(parents=True, exist_ok=True)
    for target, url in SUPPORT.items():
        if not target.exists():
            _install(target, url, progress)
    model_id = model_id or selected_model()
    if not model_ready(model_id):
        model = variant(model_id)
        if "files" in model:
            _install_files(model_dir(model_id), model["base"], model["files"], progress)
        else:
            _install(model_dir(model_id), model["url"], progress)


def covers(window, monitor):
    """(left, top, right, bottom) rectangles: the window fills the whole monitor."""
    return window[0] <= monitor[0] and window[1] <= monitor[1] and window[2] >= monitor[2] and window[3] >= monitor[3]


def fullscreen_app():
    """A game or another app fills the screen: Windows says so (exclusive fullscreen, presentation mode),
    or the foreground window covers its whole monitor, which is all a borderless game shows."""
    state = ctypes.c_int()
    ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state))
    if state.value in (2, 3, 4):  # QUNS_BUSY, QUNS_RUNNING_D3D_FULL_SCREEN, QUNS_PRESENTATION_MODE
        return True
    import win32gui

    try:
        hwnd = win32gui.GetForegroundWindow()
        if not hwnd or win32gui.GetClassName(hwnd) in ("Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"):
            return False  # the desktop and the taskbar span the screen too
        monitor = win32api.GetMonitorInfo(win32api.MonitorFromWindow(hwnd, 2))["Monitor"]
        return covers(win32gui.GetWindowRect(hwnd), monitor)
    except Exception:
        return False


def system_busy():
    """A fullscreen game or app is in front, or RAM is nearly full."""
    return fullscreen_app() or win32api.GlobalMemoryStatusEx()["MemoryLoad"] >= RAM_BUSY_PERCENT


def load_audio(path):
    """Any audio/video file -> 16 kHz mono float32 (needs ffmpeg on PATH)."""
    try:
        out = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
            capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except FileNotFoundError:
        raise RuntimeError("ffmpeg not found on PATH (install it: winget install Gyan.FFmpeg)") from None
    if out.returncode:
        raise RuntimeError(out.stderr.decode(errors="replace").strip() or "ffmpeg could not decode the file")
    return np.frombuffer(out.stdout, np.float32).copy()


def new_vad():
    """Silero VAD: a phrase ends after 0.4 s of silence, and none runs past 20 s."""
    import sherpa_onnx

    config = sherpa_onnx.VadModelConfig(
        silero_vad=sherpa_onnx.SileroVadModelConfig(
            model=str(VAD), min_silence_duration=0.4, min_speech_duration=0.25, max_speech_duration=20,
        ),
        sample_rate=SR,
    )
    return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)


def padded(samples, start, length):
    """(offset_seconds, samples) of a VAD region with PAD_SECONDS of context on both sides, so no word is clipped."""
    pad = int(PAD_SECONDS * SR)
    a, b = max(0, start - pad), min(len(samples), start + length + pad)
    return a / SR, samples[a:b]


def uses_context(model_id):
    """Transducers (Parakeet, GigaAM) time every token, so the context around a phrase can be cut away."""
    model = CATALOG.get(model_id, {})
    return not (model.get("whisper") or model.get("omnilingual") or model.get("qwen3"))


def own_words(tokens, times, lo, hi):
    """The tokens of the words that start in [lo, hi) seconds; a word's later pieces follow its first."""
    kept_tokens, kept_times, keep = [], [], False
    for i, (tok, t) in enumerate(zip(tokens, times)):
        if i == 0 or tok.startswith((" ", "▁")):
            keep = lo <= t < hi
        if keep:
            kept_tokens.append(tok)
            kept_times.append(t)
    return kept_tokens, kept_times


def context(samples, a, b):
    """Up to CONTEXT_BEFORE seconds before samples[a:b] and CONTEXT_AFTER after it."""
    return samples[max(0, a - int(CONTEXT_BEFORE * SR)):a], samples[b:b + int(CONTEXT_AFTER * SR)]


def capitalize_after(previous, new):
    """Phrases decoded apart: one that follows a finished sentence starts with a capital letter."""
    if previous and new and previous[-1]["text"].rstrip().endswith((".", "?", "!", "…")):
        for item, key in ((new[0], "text"), *(((new[0]["words"][0], "w"),) if new[0].get("words") else ())):
            item[key] = item[key][:1].upper() + item[key][1:]
    return new


class Dictation:
    """Transcribes a dictation phrase by phrase while it is recorded: by the second hotkey press only the
    last phrase is left to decode. Feed it the microphone blocks, then call finish() for the segments.
    A phrase waits until CONTEXT_AFTER seconds of what follows it are recorded, to be heard with them."""

    def __init__(self, engine):
        self.engine, self.vad = engine, new_vad()
        self.blocks, self.recorded, self.unfed, self.found = [], 0, np.zeros(0, np.float32), False
        self.waiting = []  # (start, end) samples of phrases found, not yet handed to the decoder
        self.segments, self.error, self.queue = [], None, queue.Queue()
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    def accept(self, block):
        block = np.asarray(block, np.float32)
        self.blocks.append(block)
        self.recorded += len(block)
        self.unfed = np.concatenate([self.unfed, block])
        whole = len(self.unfed) // VAD_WINDOW * VAD_WINDOW
        for i in range(0, whole, VAD_WINDOW):
            self.vad.accept_waveform(self.unfed[i:i + VAD_WINDOW])
        self.unfed = self.unfed[whole:]
        self._drain()
        self._release()

    def _drain(self):
        pad = int(PAD_SECONDS * SR)
        while not self.vad.empty():
            self.found = True
            start = self.vad.front.start
            # The VAD reports a phrase 0.4 s after it ends, so its padded end is already recorded.
            self.waiting.append((max(0, start - pad), min(self.recorded, start + len(self.vad.front.samples) + pad)))
            self.vad.pop()

    def _release(self, final=False):
        ready = [p for p in self.waiting if final or self.recorded >= p[1] + int(CONTEXT_AFTER * SR)]
        if ready:
            audio = np.concatenate(self.blocks)
            for a, b in ready:
                self.queue.put((a / SR, audio[a:b], *context(audio, a, b)))
            self.waiting = self.waiting[len(ready):]

    def _work(self):
        while (item := self.queue.get()) is not None:
            if self.error is None:
                try:
                    self.segments += capitalize_after(self.segments, self.engine.decode(*item))
                except Exception as e:
                    # The traceback's frames hold the recognizer: kept, they would pin the model (and its
                    # VRAM) past the idle unload. Clearing them keeps the file and line numbers for the log.
                    traceback.clear_frames(e.__traceback__)
                    self.error = e

    def finish(self):
        if len(self.unfed):
            self.vad.accept_waveform(self.unfed)
        self.vad.flush()
        self._drain()
        self._release(final=True)
        audio = np.concatenate(self.blocks) if self.blocks else np.zeros(0, np.float32)
        if not self.found and len(audio) >= SR // 10 and self.engine.whole_clip_fallback(audio):
            self.queue.put((0.0, audio))
        self.queue.put(None)
        self.worker.join()
        if self.error:
            error, self.error = self.error, None
            raise error
        return sorted(self.segments, key=lambda s: s["start"])


def vocabulary():
    """[(term, aliases)] from vocabulary.txt, one "Term: alias, alias*" per line: what a model writes
    instead of the term. An alias ending in * takes any ending, which covers Russian cases."""
    try:
        lines = VOCABULARY.read_text("utf-8-sig").splitlines()
    except OSError:
        return []
    out = []
    for line in (s.strip() for s in lines):
        if line and not line.startswith("#"):
            term, _, aliases = line.partition(":")
            out.append((term.strip(), [a.strip() for a in aliases.split(",") if a.strip()]))
    return out


_rules = {}


def apply_vocabulary(text):
    """Rewrite every alias the model wrote into its term: whole words, any case, longest alias first."""
    entries = vocabulary()
    key = repr(entries)
    if key not in _rules:
        rules = []
        for term, aliases in entries:
            for alias in aliases:
                words = r"\s+".join(map(re.escape, alias.rstrip("*").split()))
                tail = r"\w*" if alias.endswith("*") else r"(?!\w)"
                rules.append((len(alias), re.compile(rf"(?<!\w){words}{tail}", re.IGNORECASE), term))
        _rules.clear()
        _rules[key] = [(p, t) for _, p, t in sorted(rules, key=lambda r: -r[0])]

    def term_for(match, term):  # a sentence that began with the alias still begins with a capital
        return term[:1].upper() + term[1:] if match.group()[:1].isupper() else term

    for pattern, term in _rules[key]:
        text = pattern.sub(lambda m: term_for(m, term), text)
    return text


def hotword_terms():
    """Terms for beam-search hotwords, only with "hotwords": true in config.json: on Parakeet TDT that
    search drops the end of a phrase now and then (sherpa-onnx 2.0.1), so plain decoding is the default."""
    return [term for term, _ in vocabulary()] if read_config().get("hotwords") is True else []


def bpe_vocab(tokens, target):
    """sherpa-onnx encodes hotwords with a sentencepiece vocab; NeMo models ship only tokens.txt ("piece id")."""
    if not target.exists():
        lines = []
        for line in Path(tokens).read_text("utf-8").splitlines():
            piece, _, index = line.rpartition(" ")
            if piece and piece not in ("<blk>", "<unk>", "<pad>"):
                lines.append(f"{piece}\t-{int(index)}\n")  # score = -rank, as sentencepiece writes BPE vocabs
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(lines), "utf-8")
    return target


def _hotwords(model_id, path):
    """Beam-search arguments that bias a transducer towards the vocabulary, when hotwords are on."""
    terms = hotword_terms()
    if not terms:
        return {}
    hotwords = HOME / "hotwords.txt"  # vocabulary.txt without comments, the format sherpa-onnx reads
    hotwords.write_text("".join(t + "\n" for t in terms), "utf-8")
    return {
        "decoding_method": "modified_beam_search", "hotwords_file": str(hotwords), "hotwords_score": HOTWORDS_SCORE,
        "modeling_unit": "bpe", "bpe_vocab": str(bpe_vocab(path / "tokens.txt", HOME / "bpe" / f"{model_id}.vocab")),
    }


def _cpu_files(model_id):
    """The build to run on the CPU when CUDA fails: int8 if downloaded, else the GPU build. Never a download."""
    model = CATALOG[model_id]
    return model if (MODELS / model["dir"]).exists() else variant(model_id, "cuda")


def _create(sherpa_onnx, model_id, provider, files=None):
    """The recognizer for one catalogue entry on "cpu" or "cuda", from `files` (a variant; default: its own)."""
    model, files = CATALOG[model_id], files or variant(model_id, provider)
    path = MODELS / files["dir"]
    common = {"num_threads": THREADS, "provider": provider}
    if model.get("whisper"):
        prefix = model["whisper"]
        return sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(path / f"{prefix}-encoder.int8.onnx"),
            decoder=str(path / f"{prefix}-decoder.int8.onnx"),
            tokens=str(path / f"{prefix}-tokens.txt"),
            language="",  # detect it
            **common,
        )
    if model.get("omnilingual"):
        return sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
            model=str(path / "model.int8.onnx"), tokens=str(path / "tokens.txt"), **common,
        )
    if model.get("qwen3"):  # an LLM decoder: the vocabulary goes in as context, no beam search involved
        return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(path / "conv_frontend.onnx"), encoder=str(path / "encoder.int8.onnx"),
            decoder=str(path / "decoder.int8.onnx"), tokenizer=str(path / "tokenizer"),
            hotwords=",".join(term.replace(",", " ") for term, _ in vocabulary()), **common,
        )
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(path / files.get("encoder", "encoder.int8.onnx")),
        decoder=str(path / files.get("decoder", "decoder.int8.onnx")),
        joiner=str(path / files.get("joiner", "joiner.int8.onnx")),
        tokens=str(path / "tokens.txt"),
        model_type="nemo_transducer",
        **common,
        **_hotwords(model_id, path),
    )


class Engine:
    """Lazily loaded recognizer + diarizer, shared by the tray app, CLI and MCP server."""

    def __init__(self):
        self._lock = threading.Lock()
        self._asr = self._loaded = self._diarizer = self._watcher = None
        self._cpu_asr = None  # stands in for the GPU model on a phrase CUDA failed on
        self.provider = None  # where the loaded model runs: "cpu" or "cuda"
        self._key = None  # (model, device setting, vocabulary, gaming) the loaded model was built for
        self.gaming = False  # Auto and a fullscreen app in front at the last hotkey press: run on the CPU
        self.model_id = None  # None follows the selection in config.json; `--model` pins it
        self.last_used = time.monotonic()

    @property
    def wanted(self):
        return self.model_id or selected_model()

    def delete(self, model_id):
        """Both builds of the model: int8 and, if downloaded, the GPU one."""
        with self._lock:
            if self._loaded == model_id:
                self._asr = self._cpu_asr = None
            for files in (CATALOG[model_id], CATALOG[model_id].get("gpu")):
                if files and (MODELS / files["dir"]).exists():
                    shutil.rmtree(MODELS / files["dir"])

    def load(self):
        """At the hotkey press. In Auto, a fullscreen game in front sends this dictation to the CPU; checked
        here only, so a game going fullscreen mid-dictation does not swap the model under it."""
        with self._lock:
            self.gaming = provider_setting() == "auto" and fullscreen_app()
            self._recognizer()
            self.last_used = time.monotonic()

    def is_loaded(self, model_id):
        return self._asr is not None and self._loaded == model_id

    def runtime(self):
        from importlib.metadata import version

        gpu = f"GPU: {_cuda['device']}, " if _cuda.get("device") and not _cuda.get("error") else ""
        return f"Runtime: sherpa-onnx {version('sherpa-onnx')}, {gpu}CPU: {THREADS} threads"

    def _should_unload(self):
        idle = time.monotonic() - self.last_used
        return idle > IDLE_UNLOAD_SECONDS or (idle > BUSY_UNLOAD_SECONDS and system_busy())

    def _watch(self):
        while True:
            time.sleep(WATCH_SECONDS)
            with self._lock:  # waits out a running transcription, which then counts as fresh use
                if (self._asr or self._diarizer or self._cpu_asr) and self._should_unload():
                    self._asr = self._diarizer = self._cpu_asr = None
                    logging.getLogger("voicely").info("model unloaded")

    def _recognizer(self):
        if self._watcher is None:
            self._watcher = threading.Thread(target=self._watch, daemon=True)
            self._watcher.start()
        wanted, setting = self.wanted, provider_setting()
        terms = [t for t, _ in vocabulary()] if CATALOG[wanted].get("qwen3") else hotword_terms()
        # Another model, another device in the tray, a game started or left, or an edited vocabulary: reload.
        key = (wanted, setting, terms, self.gaming)
        if self._asr is None or self._key != key:
            self._asr = self._cpu_asr = None  # free the old model first: never two in RAM
            ensure_models(wanted)
            import sherpa_onnx

            provider, note = pick_provider(setting, cuda_build(), setting != "cpu" and cuda_build() and cuda_error())
            files = None
            if provider == "cuda" and "gpu" not in CATALOG[wanted]:
                provider = "cpu"  # measured: int8 models run no faster on the GPU than on the CPU
            elif provider == "cuda" and self.gaming:  # whatever build is on disk: never a download mid-game
                provider, files, note = "cpu", _cpu_files(wanted), "a fullscreen app is in front, the GPU is left to it"
            started = time.monotonic()
            try:
                self._asr = _create(sherpa_onnx, wanted, provider, files)
            except Exception as e:
                if provider == "cpu":
                    raise
                provider, note = "cpu", f"CUDA failed ({e}); using the CPU"
                self._asr = _create(sherpa_onnx, wanted, provider, _cpu_files(wanted))
            self._loaded, self._key, self.provider = wanted, key, provider
            logging.getLogger("voicely").info("%s loaded on %s in %.1f s%s", wanted, provider,
                                              time.monotonic() - started, f" ({note})" if note else "")
            if note:
                log(note)
        return self._asr

    def whole_clip_fallback(self, samples):
        """A short clip the VAD calls silent is still decoded whole: a quiet "да" must not vanish.
        Not for Whisper, which invents sentences on silence."""
        return len(samples) <= MAX_DIRECT_SECONDS * SR and "whisper" not in CATALOG.get(self.wanted, {})

    def _chunks(self, samples):
        """(offset_seconds, samples) per phrase: speech cut at pauses, whatever the length.
        Parakeet decoding a whole clip lost everything after a switch from Russian to English."""
        vad, found = new_vad(), False
        for i in range(0, len(samples) + VAD_WINDOW, VAD_WINDOW):
            if i < len(samples):
                vad.accept_waveform(samples[i:i + VAD_WINDOW])
            else:
                vad.flush()
            while not vad.empty():
                found = True
                yield padded(samples, vad.front.start, len(vad.front.samples))
                vad.pop()
        if not found and self.whole_clip_fallback(samples):
            yield 0.0, samples

    def decode(self, offset, chunk, before=None, after=None):
        """One phrase -> its sentence segments, offset into the recording; `before`/`after` are the audio
        around it, heard as context on models with token times."""
        with self._lock:
            asr = self._recognizer()
            if not uses_context(self._loaded):
                before = after = None
            segments = self._decode_safely(asr, offset, chunk, before, after)
            self.last_used = time.monotonic()
            return segments

    def _decode_safely(self, asr, offset, chunk, before=None, after=None):
        """A phrase that fails on CUDA is decoded again on the CPU; the next one tries the GPU again.
        Happened when cublas and cublasLt loaded from different CUDA 12 copies (CUBLAS_STATUS_INVALID_VALUE);
        cuda_error() now prevents that."""
        try:
            return self._decode(asr, offset, chunk, before, after)
        except RuntimeError as e:
            if self.provider != "cuda":
                raise
            logging.getLogger("voicely").warning("CUDA failed on a phrase, decoded on the CPU: %s",
                                                 str(e).split(" ; ")[0])
            if self._cpu_asr is None:
                import sherpa_onnx

                self._cpu_asr = _create(sherpa_onnx, self._loaded, "cpu", _cpu_files(self._loaded))
            return self._decode(self._cpu_asr, offset, chunk, before, after)

    def _decode(self, asr, offset, chunk, before=None, after=None):
        empty = np.zeros(0, np.float32)
        before = empty if before is None else before
        after = empty if after is None else after
        stream = asr.create_stream()
        # Half a second of trailing silence lets the transducer flush the last word. More changes words
        # mid-phrase (the encoder attends to all of it), so no padding to recurring lengths for cuDNN.
        stream.accept_waveform(SR, np.concatenate([before, chunk, after, np.zeros(SR // 2, np.float32)]))
        asr.decode_stream(stream)
        r = stream.result
        lead, end = len(before) / SR, offset + len(chunk) / SR
        if r.timestamps:
            tokens, times = r.tokens, r.timestamps
            if len(before) or len(after):  # keep the words that start inside this phrase
                # A phrase's first word is timed up to ~0.3 s early; the previous phrase's words start earlier
                # still (0.4 s of silence separates phrases), so the lower bound can be that generous.
                tokens, times = own_words(tokens, times, lead - 0.3, lead + len(chunk) / SR - WORD_TOLERANCE)
            segments = sentences(tokens, times, offset - lead, end)
        elif len(before) or len(after):  # no token times to cut the context away with
            return self._decode(asr, offset, chunk)
        elif r.text.strip():  # no token timing (Whisper, Qwen3-ASR): the phrase is the segment
            segments = [{"start": offset, "end": end, "text": r.text.strip(), "words": []}]
        else:
            segments = []
        for s in segments:
            s["text"] = apply_vocabulary(s["text"])
        return segments

    def transcribe(self, samples):
        """16 kHz float32 -> sentence segments [{start, end, text, words: [{w, s, e}]}] in seconds."""
        samples = np.asarray(samples, np.float32)
        if len(samples) < SR // 10:
            return []
        with self._lock:
            asr = self._recognizer()
            segments = []
            for offset, chunk in self._chunks(samples):
                a = round(offset * SR)
                before, after = context(samples, a, a + len(chunk)) if uses_context(self._loaded) else (None, None)
                segments += capitalize_after(segments, self._decode_safely(asr, offset, chunk, before, after))
            self.last_used = time.monotonic()
            return segments

    def diarize(self, samples):
        """16 kHz float32 -> [(start, end, speaker_index)] sorted by start."""
        with self._lock:
            if self._diarizer is None:
                ensure_models(self.wanted)
                import sherpa_onnx

                setting = provider_setting()
                provider, _ = pick_provider(setting, cuda_build(), setting != "cpu" and cuda_build() and cuda_error())
                try:
                    self._diarizer = _diarizer(sherpa_onnx, provider)
                except Exception as e:  # a call transcript must not fail on a CUDA problem
                    if provider == "cpu":
                        raise
                    logging.getLogger("voicely").warning("diarization: CUDA failed (%s); using the CPU", e)
                    self._diarizer = _diarizer(sherpa_onnx, "cpu")
            result = self._diarizer.process(np.asarray(samples, np.float32)).sort_by_start_time()
            self.last_used = time.monotonic()
            return [(s.start, s.end, s.speaker) for s in result]


def _diarizer(sherpa_onnx, provider):
    """pyannote segmentation 3.0 + WeSpeaker embeddings (both fp32, so CUDA pays off) on "cpu" or "cuda"."""
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(SEGMENTATION / "model.onnx")),
            num_threads=THREADS, provider=provider,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(EMBEDDING), num_threads=THREADS, provider=provider),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=0.5),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise RuntimeError("diarization models are incomplete")
    return sherpa_onnx.OfflineSpeakerDiarization(config)


def sentences(tokens, times, offset, chunk_end):
    """BPE tokens with start times -> sentence segments carrying word-level timing."""
    words = []
    for tok, t in zip(tokens, times):
        if not words or tok.startswith((" ", "▁")):
            words.append({"w": tok.replace("▁", " ").strip(), "s": round(offset + t, 2)})
        else:
            words[-1]["w"] += tok
    words = [w for w in words if w["w"]]
    for i, w in enumerate(words):
        nxt = words[i + 1]["s"] if i + 1 < len(words) else chunk_end
        w["e"] = round(min(nxt, w["s"] + 1.5), 2)  # a pause after a word is not part of it
    out, cur = [], []
    for w in words:
        cur.append(w)
        if w["w"].endswith((".", "?", "!", "…")):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return [{"start": ws[0]["s"], "end": ws[-1]["e"], "text": " ".join(x["w"] for x in ws), "words": ws} for ws in out]


def label_speakers(segments, turns, you=None):
    """Give each segment the diarized speaker it overlaps most: 'You' for index `you`, else 'Speaker N'."""
    names = {}
    for seg in segments:
        best, overlap = None, 0.0
        for start, end, spk in turns:
            o = min(seg["end"], end) - max(seg["start"], start)
            if o > overlap:
                best, overlap = spk, o
        if best is None and turns:  # no overlap: nearest turn
            best = min(turns, key=lambda t: min(abs(t[0] - seg["end"]), abs(t[1] - seg["start"])))[2]
        if best is None:
            seg["speaker"] = "Speaker 1"
            continue
        if best == you:
            seg["speaker"] = "You"
        else:
            names.setdefault(best, f"Speaker {len(names) + 1}")
            seg["speaker"] = names[best]
        seg["speaker_id"] = int(best)
    return segments
