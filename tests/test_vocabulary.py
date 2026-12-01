"""Vocabulary (~/.voicely/vocabulary.txt): "Term: alias, alias*" lines rewrite what a model heard into the
term, for every model. Beam-search hotwords for Parakeet are opt-in ("hotwords": true in config.json):
in sherpa-onnx 2.0.1 that search drops the end of phrases. Run: python tests/test_vocabulary.py"""
import json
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
        def from_omnilingual_asr_ctc(cls, **kw):
            cls.calls.append(("omnilingual", kw))
            return "asr"

        @classmethod
        def from_qwen3_asr(cls, **kw):
            cls.calls.append(("qwen3", kw))
            return "asr"


try:
    # The file: "Term: aliases", comments and blanks skipped; a bare term has no aliases.
    assert engine.vocabulary() == []
    engine.VOCABULARY.write_text(
        "# Jira\nJira: джира, джир*, Jair\nstory points: стори поинтс, стаурипоинт*\n\n  backlog  \nPR: пиар\n", "utf-8")
    assert engine.vocabulary() == [("Jira", ["джира", "джир*", "Jair"]), ("story points", ["стори поинтс", "стаурипоинт*"]),
                                   ("backlog", []), ("PR", ["пиар"])]

    fix = engine.apply_vocabulary
    assert fix("Закрой тикет в джире и подними стаурипоинтс до 5.") == "Закрой тикет в Jira и подними story points до 5."
    assert fix("Джира опять упала.") == "Jira опять упала."  # any case
    assert fix("Стори поинтс посчитаем потом.") == "Story points посчитаем потом."  # a sentence still starts upper case
    assert fix("Сделай пиар и закрой задачу в Jair.") == "Сделай PR и закрой задачу в Jira."
    assert fix("Пиарщик придёт завтра.") == "Пиарщик придёт завтра."  # whole words only, unless the alias ends in *
    assert fix("джирарди") == "Jira"  # * takes any ending: Russian cases ("джиру", "джире") need one line
    assert fix("") == ""

    # tokens.txt -> bpe.vocab for the opt-in hotwords: sentencepiece order as scores, blank and unk left out.
    tokens = home / "tokens.txt"
    tokens.write_text("<unk> 0\n▁the 1\ns 2\n▁story 3\n<blk> 4\n", "utf-8")
    vocab = engine.bpe_vocab(tokens, home / "bpe" / "m.vocab")
    assert vocab.read_text("utf-8") == "▁the\t-1\ns\t-2\n▁story\t-3\n"

    model_dir = engine.MODELS / engine.CATALOG["parakeet-tdt-0.6b-v3"]["dir"]
    model_dir.mkdir(parents=True)
    shutil.copy(tokens, model_dir / "tokens.txt")
    engine._create(FakeSherpa, "parakeet-tdt-0.6b-v3", "cpu")
    assert "hotwords_file" not in FakeSherpa.OfflineRecognizer.calls[-1][1]  # off by default: greedy, nothing dropped

    engine.CONFIG.write_text(json.dumps({"hotwords": True}), "utf-8")
    engine._create(FakeSherpa, "parakeet-tdt-0.6b-v3", "cpu")
    kind, kw = FakeSherpa.OfflineRecognizer.calls[-1]
    assert kw["decoding_method"] == "modified_beam_search" and kw["modeling_unit"] == "bpe"
    assert Path(kw["hotwords_file"]).read_text("utf-8") == "Jira\nstory points\nbacklog\nPR\n"
    assert Path(kw["bpe_vocab"]).exists() and model_dir not in Path(kw["bpe_vocab"]).parents

    engine._create(FakeSherpa, "omnilingual-1b", "cpu")  # models without hotword support ignore it
    assert "hotwords_file" not in FakeSherpa.OfflineRecognizer.calls[-1][1]

    # Qwen3-ASR takes the terms as context for its language model, always: no beam search to break.
    engine.CONFIG.write_text("{}", "utf-8")
    engine._create(FakeSherpa, "qwen3-asr-0.6b", "cpu")
    kind, kw = FakeSherpa.OfflineRecognizer.calls[-1]
    assert kind == "qwen3" and kw["hotwords"] == "Jira,story points,backlog,PR"
    q = engine.model_dir("qwen3-asr-0.6b")
    assert all(Path(kw[k]).parent == q for k in ("conv_frontend", "encoder", "decoder"))
    print("ok")
finally:
    shutil.rmtree(home, ignore_errors=True)
