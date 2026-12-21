"""Search over transcripts: store.search / store.search_text and `voicely search`. Run: python tests/test_search.py"""
import argparse
import contextlib
import io
import json
import os
import shutil
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

home = Path(tempfile.mkdtemp())
transcripts = Path(tempfile.mkdtemp())
os.environ["VOICELY_HOME"] = str(home)
os.environ["VOICELY_TRANSCRIPTS"] = str(transcripts)

try:
    from voicely import cli, store  # noqa: E402

    def seg(start, end, text):
        return {"start": start, "end": end, "text": text}

    d1 = store.save_dictation("Открой JIRA и посмотри задачи.", "Word")        # a: lowercase word inside
    d2 = store.save_dictation("Написал ещё один текст.", "Word")               # b: ё inside
    f1 = store.save_file_transcript("report.mp3", [seg(0.0, 1.0, "В отчёте обсуждали JIRA и сроки.")], "model")
    call_dir = store.BASE / "calls" / "2025-01-01_00-00-00-000"
    call_dir.mkdir(parents=True)
    c1 = store.save_call(call_dir, [seg(0.0, 1.0, "Обсудили правку на доске"), seg(5.0, 6.0, "и закрыли тикет JIRA")],
                         started=datetime(2025, 1, 1, 12, 0, 0), source_app="Zoom")

    # e: distinct mtimes so the order is unambiguous (d2 newest, then c1, then f1, then d1)
    base = (datetime.now() - timedelta(days=10)).timestamp()
    for i, p in enumerate([d1, c1, f1, d2]):
        os.utime(p, (base + 100 * i, base + 100 * i))

    # a: case does not matter
    assert {k for k, *_ in store.search("JIRA")} == {"dictations", "files", "calls"}
    assert d1.stem in {i for i in (r[1] for r in store.search("jira", kind="dictations"))}
    # b: ё equals е, both ways
    assert d2.stem in {i for i in (r[1] for r in store.search("еще"))}
    assert d2.stem in {i for i in (r[1] for r in store.search("ещё"))}
    # c: the file header (lines between ---) does not participate
    assert store.search("dictation") == []
    assert store.search("transcription") == []
    # d: kind filter
    assert {k for k, *_ in store.search("JIRA", kind="calls")} == {"calls"}  # noqa: *_ tolerates the snippet
    # e: newest first
    stamps = {i: m for _, i, _, m in store.entries()}
    found = [r[1] for r in store.search("JIRA")]
    assert [stamps[i] for i in found] == sorted((stamps[i] for i in found), reverse=True)
    # f: a phrase broken by a line break in the call text
    assert "доске\n\nи" in c1.read_text(encoding="utf-8")
    assert call_dir.name in {i for i in (r[1] for r in store.search("правку на доске и закрыли"))}
    # g: snippet contains the match and is at most 100 chars
    for _, i, _, _, sn in store.search("JIRA"):
        assert "jira" in sn.lower() and len(sn) <= 100
    # h: whitespace-only query finds nothing
    assert store.search("   ") == [] and store.search("") == []
    # search_text: same columns as list_text but with snippet
    rows = store.search("JIRA")
    assert len(store.search_text(rows, "JIRA").splitlines()) == len(rows)
    assert "No transcripts mention 'xyz'" in store.search_text([], "xyz")

    # i: the command
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cli.cmd_search(argparse.Namespace(query="jira", kind=None, json=True))
    data = json.loads(buf.getvalue())
    assert isinstance(data, list) and data
    assert {"id", "kind", "modified", "path", "snippet"} <= set(data[0])
    try:
        cli.cmd_search(argparse.Namespace(query="jira", kind="nonsense", json=True))
        raise AssertionError("unknown kind did not exit")
    except SystemExit:
        pass

    print("ok")
finally:
    shutil.rmtree(home, ignore_errors=True)
    shutil.rmtree(transcripts, ignore_errors=True)