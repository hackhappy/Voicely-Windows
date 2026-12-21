# Voicely for Windows

Windows port of [Voicely](https://github.com/StulkovLD/Voicely) (macOS, Swift; via the [hackhappy/Voicely](https://github.com/hackhappy/Voicely) fork and its Voicely Lab model picker). Same features, same file layout — rebuilt on Python + sherpa-onnx.

- **Dictation** — `Alt+Space`, speak, `Alt+Space` again: text lands at the caret (clipboard + Ctrl+V with your clipboard restored and kept out of Win+V history; typed into terminals). No target → it stays on the clipboard, the pill says "press Ctrl+V".
- **Calls** — tray → Record Call: microphone + system audio (WASAPI loopback), mixed, transcribed, diarized; your voice is `You`.
- **Files** — tray → Transcribe File..., or `voicely transcribe <file> [--diarize]`.
- **MCP** — `voicely mcp` (tools: `transcribe_file`, `list_transcripts`, `search_transcripts`, `get_transcript`, `get_last_call`); `voicely connect` registers it with Claude Code / Codex / Cursor.
- **Offline** — every model below runs on-device; speakers are separated with pyannote segmentation 3.0 + WeSpeaker.

## Install / update

```powershell
.\install.ps1          # runs on the CPU
.\install.ps1 -Cuda    # NVIDIA GPU: Parakeet Ultra about 4x faster than on the CPU
```

Needs `uv` and `ffmpeg` on PATH. Puts Python, the app and the default model (~670 MB with diarization) in `~\.voicely`, `voicely.exe` in `~\.local\bin`, and a **Voicely** shortcut in the Start Menu.

`-Cuda` swaps in the sherpa-onnx CUDA 12 build with the CUDA runtime, cuBLAS, cuFFT and cuDNN 9 as Python wheels (about 1.5 GB; no CUDA toolkit needed, any current NVIDIA driver works), and downloads the GPU build of the model: Parakeet Ultra in fp32, ~2.4 GB on disk, ~3 GB of VRAM. Models without a GPU build keep running on the CPU: their int8 weights were no faster on an RTX 4060. If CUDA fails to start, the model runs on the CPU and `Logs\voicely.log` says why.

## Dictation speed

Every recording is cut into phrases at pauses (Silero VAD), and each phrase is transcribed while you are still speaking, so after the second `Alt+Space` only the last phrase is left. Time from the second press to text, median over 7 clips on an i7-13700HX: **185 ms** with Parakeet Ultra on an RTX 4060 Laptop, **250 ms** on the CPU; decoding the whole recording at the stop took 1.5 s on the CPU.

Cutting at pauses also fixed a Parakeet Ultra bug: a short dictation that switched from Russian to English lost everything after the switch (`tests/test_mixed_language.py`).

## Models

Tray → **Model**: a model marked `[downloaded]` is a switch; any other asks first, then downloads. **Delete Downloaded Model** frees the disk space. The choice also applies to the CLI and the MCP server.

| Id | Model | Download | Languages | RAM | CPU* | GPU* |
|---|---|---|---|---|---|---|
| `parakeet-ultra` (default) | Parakeet Ultra | ~640 MB, GPU build ~2.4 GB | 25 European | ~1.6 GB | 8.3× | 31.6× |
| `parakeet-tdt-0.6b-v3` | Parakeet V3 | ~465 MB | 25 European | ~1.5 GB | 8.5× | — |
| `gigaam-v3-ru` | GigaAM V3 RU | ~160 MB | Russian only | ~1.2 GB | 5.5×† | — |
| `omnilingual-1b` | Omnilingual 1B | ~750 MB | 1600, incl. Armenian | ~2.4 GB | 8.2× | — |
| `qwen3-asr-0.6b` | Qwen3-ASR 0.6B (experimental) | ~840 MB | 52 | ~2.1 GB | 3.0× | — |
| `whisper-turbo` | Whisper Turbo | ~540 MB | any | ~2.5 GB | 3.2× | — |
| `whisper-large-v3` | Whisper Large V3 | ~1 GB | any | ~4.3 GB | 0.3×† | — |

\* Times faster than real time over 24 dictation-length clips (414 s), cut into phrases as in a dictation: an idle i7-13700HX with 12 threads, and an RTX 4060 Laptop for the GPU build. † Not measured again: whole clips on the CPU while another process held 12 cores. RAM is the peak on a 38-second recording (Qwen3-ASR: 60 seconds).

On the 6 clips with a reference text (Russian with Jira terms, switches between Russian and English) Parakeet Ultra made the fewest word errors: 20.5%, against 24.4% for Parakeet V3 and Omnilingual, 28.2% for Whisper Turbo and 30.8% for Qwen3-ASR. With a Jira vocabulary it made 10.3%.

A model loads when you press the hotkey and leaves memory after 5 minutes idle, or after 1 minute behind a fullscreen game or when RAM is over 85% full. `Logs\voicely.log` records each unload.

Parakeet Ultra is a community int8 conversion of `moondream/parakeet-ultra`, and its GPU build is the sherpa-onnx author's fp32 export, so both downloads are pinned to one revision and every file is checked against a SHA-256 before it is used. Whisper and Qwen3-ASR give no word timing (the published Whisper exports have no cross-attention outputs, which sherpa-onnx needs for it), so their `transcript.jsonl` and `.srt` are per phrase.

For Armenian use Omnilingual 1B. On 20 read clips from FLEURS (`hy_am` dev) it made 3.8% character errors against 69% for Whisper Turbo, which also cut phrases short; Parakeet does not know the language. Omnilingual writes lower case without punctuation.

## Vocabulary

`~\.voicely\vocabulary.txt` fixes how terms are spelled: one term per line, then what the model writes instead.

```
# Term: what the model writes instead, comma-separated; * takes any ending
Jira: джира, джир*, джер
story points: стори поинт*, стаурипоинт*
PR: пиар, пиара
```

The rewrite applies to every model's text: whole words, any case. Find the misspellings in your transcripts or with Compare Models below. Qwen3-ASR also gets the terms as context. Parakeet can instead be steered with beam-search hotwords, `"hotwords": true` in `config.json`; that is off by default because in sherpa-onnx 2.0.1 this search sometimes drops the end of a phrase on Parakeet.

## Compare models

Tray → Model → **Compare Models on Last Dictation…** runs your last dictation through every downloaded model, the way a dictation is transcribed, and opens a report: load time, transcription time, speed, the device each model ran on, and every model's text with the words the others heard differently in bold. The audio stays in memory only. For files: `voicely compare <files or folders> [--models id,id]`; a `.txt` with the same name as an audio file is its reference, and the report adds word and character error rates. Reports go to `Documents\Voicely\comparisons`.

## Evals

`voicely eval [--models id,id] [--clips <folder>]` runs fixed dictation cases through every downloaded model and saves a report to `Documents\Voicely\evals`: which checks pass, WER, how many English terms came out in Latin letters, and speed. The cases are in [`voicely/eval_cases.json`](voicely/eval_cases.json); spoken ones are synthesized once with the Windows voices (Irina, Pavel, David, Zira) and cached in `~\.voicely\evals`.

| Group | Cases | Passes when |
|---|---|---|
| Russian + Jira terms | ticket, backlog, PR, daily, staging, epic | WER under 60–70%; English terms in Latin letters are counted |
| Language switch | RU→EN→RU, EN→RU, RU→EN | every sentence is there, in its language |
| Plain speech | Russian, English | WER under 25% / 20% |
| Long dictation | six sentences, over 25 s | no sentence lost, WER under 30% |
| Edge cases | one word, silence, quiet noise | the word is there; silence and noise give no text |

The Windows voices are not yours: add your own recordings with `--clips` (a `.txt` with the same name is the reference) to score the models on your voice. Armenian has no Windows voice, so it needs your clips too.

## Settings

Tray → **Device**: Auto (the GPU when installed with `-Cuda` and a GPU is present), GPU or CPU; the label shows where the loaded model really runs. In Auto a dictation started while a game or another app fills the screen runs on the CPU and leaves the VRAM to the game: Windows reports exclusive fullscreen, or the foreground window covers its whole monitor (borderless games). A fullscreen app also makes the model leave memory after 1 minute idle instead of 5. Tray → **Open Logs** opens `~\.voicely\Logs`. `~\.voicely\config.json`, besides what the tray menu sets:

| Key | Values |
|---|---|
| `provider` | `auto` (default), `cuda` (or `gpu`), `cpu`: the same as tray → Device |
| `hotwords` | `false` (default), `true`: beam-search hotwords from `vocabulary.txt` for Parakeet |

## Where things are

| What | Where |
|---|---|
| Transcripts | `Documents\Voicely\{dictations,calls,files}` |
| Model comparisons, evals | `Documents\Voicely\comparisons`, `Documents\Voicely\evals` |
| Models, settings, logs | `~\.voicely\` (`config.json`, `vocabulary.txt`, `Logs\voicely.log`, `Logs\insertion.jsonl`) |
| Failed dictation audio | `~\.voicely\failed-dictations\` |

Autostart: copy the Start Menu shortcut into `shell:startup`.

## CLI

```
voicely transcribe <file> [--model <id>] [--diarize] [--format md|txt|jsonl] [--timestamps] [--save]
voicely models
voicely download [<id>]
voicely compare <files or folders> [--models <id>,<id>]
voicely eval [--models <id>,<id>] [--clips <folder>]
voicely list [dictations|calls|files] [--json]
voicely search <text> [dictations|calls|files] [--json]
voicely show <id|last|last-call|last-file|last-dictation>
voicely status | mcp | connect [claude|codex|cursor]
```

## Credits

Parakeet TDT 0.6B v3 — NVIDIA (CC-BY-4.0). Parakeet Ultra — moondream (CC-BY-4.0), sherpa-onnx conversions by Alexqwqw (int8) and csukuangfj (fp32). GigaAM — SberDevices (MIT). Omnilingual ASR — Meta (Apache-2.0). Qwen3-ASR — Alibaba Qwen (Apache-2.0). Whisper — OpenAI (MIT). Runtime — [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (Apache-2.0).
