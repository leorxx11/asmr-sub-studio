"""Unit tests for chapter parsing, naming, subtitle split, and merge."""

from pathlib import Path

from asmr_sub_studio.core.chapters import (
    Chapter,
    make_track_stem,
    merge_chapter_subtitles,
    parse_chapters_text,
    resolve_default_split_dir,
    split_subtitle_by_chapters,
)
from asmr_sub_studio.core.translator import parse_subtitle_file


def test_parse_markdown_alternating_chapters():
    raw = """
    [00:00:00](https://example.com/#)
    [1. Opening Track...!](https://example.com/#)
    [00:04:37](https://example.com/#)
    [2. Main Chapter A](https://example.com/#)
    [01:10:05](https://example.com/#)
    [3. Epilogue](https://example.com/#)
    """
    chs = parse_chapters_text(raw, total_duration_ms=4_500_000)
    assert len(chs) == 3
    assert chs[0].start_ms == 0 and chs[0].end_ms == 277_000
    assert chs[0].title == "1. Opening Track...!"
    assert chs[1].start_ms == 277_000 and chs[1].end_ms == 4_205_000
    assert chs[2].end_ms == 4_500_000


def test_parse_same_line_youtube_chapters():
    raw = "00:00 Intro\n04:37 - Part 2\n01:05:10 Finale"
    chs = parse_chapters_text(raw)
    assert len(chs) == 3
    assert chs[1].start_ms == 277_000 and chs[1].title == "Part 2"
    assert chs[2].start_ms == 3_910_000 and chs[2].end_ms is None


def test_make_track_stem_preserves_metadata_and_dedups_collisions():
    used: set[str] = set()
    c1 = Chapter(1, 0, 1000, "01_1. Opening...!")
    c2 = Chapter(2, 1000, 2000, "Bonus")
    c3 = Chapter(3, 2000, 3000, "Bonus")
    assert make_track_stem(c1, used) == "01_1. Opening...!"
    assert make_track_stem(c2, used) == "Bonus"
    assert make_track_stem(c3, used) == "03_Bonus"


def test_resolve_default_split_dir_uses_rj_code(tmp_path: Path):
    lib = tmp_path / "library"
    lib.mkdir()
    out = resolve_default_split_dir(tmp_path / "RJ12345678.m4a", str(lib))
    assert out == lib / "RJ12345678"


def test_split_and_merge_subtitle_roundtrip(tmp_path: Path):
    src = tmp_path / "full.srt"
    src.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nLine one\n\n"
        "2\n00:01:05,000 --> 00:01:08,000\nLine two\n",
        encoding="utf-8",
    )
    chs = [
        Chapter(1, 0, 60_000, "01_Track A...!"),
        Chapter(2, 60_000, 120_000, "02_Track B"),
    ]
    out_dir = tmp_path / "split"
    files, manifest = split_subtitle_by_chapters(src, chs, out_dir, reset_timestamps=True)
    assert len(files) == 2
    assert files[0].name == "01_Track A...!.srt"
    t2 = parse_subtitle_file(files[1])
    assert t2[0].start_ms == 5000

    merged = merge_chapter_subtitles(manifest, suffix="", out_base=tmp_path / "merged", write_vtt=True)
    assert len(merged) == 1 and merged[0].name == "merged.vtt"
    m_entries = parse_subtitle_file(merged[0])
    assert len(m_entries) == 2
    assert m_entries[1].start_ms == 65_000
