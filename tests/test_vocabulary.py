"""Vocabulary hints (~/.voicely/vocabulary.txt) for Parakeet and Qwen3-ASR. Run: python tests/test_vocabulary.py"""
import os
import shutil
import tempfile
from pathlib import Path

home = Path(tempfile.mkdtemp())
os.environ["VOICELY_HOME"] = str(home)
from voicely import engine  # noqa: E402


class FakeSherpa:
    """Records how each recognizer would be built."""
    class OfflineRecognizer:
        calls = []

        @classmethod
        def from_transducer(cls, **kw):
            cls.calls.append(("transducer", kw))
            return "asr"

        @classmethod
        def from_qwen3_asr(cls, **kw):
            cls.calls.append(("qwen3", kw))
            return "asr"

        @classmethod
        def from_omnilingual_asr_ctc(cls, **kw):
            cls.calls.append(("omnilingual", kw))
            return "asr"


try:
    # The file: one term per line, comments and blanks skipped, an explicit " :boost" kept.
    assert engine.vocabulary() == []
    engine.VOCABULARY.write_text("# Jira\nstory points\n\n  backlog  \nPR :3.0\n", "utf-8")
    assert engine.vocabulary() == ["story points", "backlog", "PR :3.0"]

    # tokens.txt -> bpe.vocab: sentencepiece order as scores, blank and unk left out.
    tokens = home / "tokens.txt"
    tokens.write_text("<unk> 0\n▁the 1\ns 2\n▁story 3\n<blk> 4\n", "utf-8")
    vocab = engine.bpe_vocab(tokens, home / "bpe" / "m.vocab")
    assert vocab.read_text("utf-8") == "▁the\t-1\ns\t-2\n▁story\t-3\n"
    assert engine.bpe_vocab(tokens, home / "bpe" / "m.vocab") == vocab  # built once

    # A transducer with a vocabulary switches to beam search with hotwords; without one it stays greedy.
    model_dir = engine.MODELS / engine.CATALOG["parakeet-tdt-0.6b-v3"]["dir"]
    model_dir.mkdir(parents=True)
    shutil.copy(tokens, model_dir / "tokens.txt")
    engine._create(FakeSherpa, "parakeet-tdt-0.6b-v3", "cpu")
    kind, kw = FakeSherpa.OfflineRecognizer.calls[-1]
    assert kw["decoding_method"] == "modified_beam_search" and kw["modeling_unit"] == "bpe"
    assert Path(kw["hotwords_file"]).read_text("utf-8") == "story points\nbacklog\nPR :3.0\n"
    assert Path(kw["bpe_vocab"]).exists() and kw["hotwords_score"] == engine.HOTWORDS_SCORE
    assert model_dir not in Path(kw["bpe_vocab"]).parents  # the downloaded model folder stays as verified

    engine.VOCABULARY.write_text("# nothing yet\n", "utf-8")
    engine._create(FakeSherpa, "parakeet-tdt-0.6b-v3", "cpu")
    assert "hotwords_file" not in FakeSherpa.OfflineRecognizer.calls[-1][1]

    # Models without hotword support ignore the file.
    engine.VOCABULARY.write_text("backlog\n", "utf-8")
    engine._create(FakeSherpa, "omnilingual-1b", "cpu")
    assert "hotwords_file" not in FakeSherpa.OfflineRecognizer.calls[-1][1]
    print("ok")
finally:
    shutil.rmtree(home, ignore_errors=True)
