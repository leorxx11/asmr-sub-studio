"""Cross-platform audio/video chapter parser, lossless FFmpeg splitter, and subtitle merger."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from asmr_sub_studio.core.translator import (
    SubEntry,
    format_srt_ms,
    parse_subtitle_file,
    write_subtitle_outputs,
)

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".wma", ".opus"}
VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv"}
SUBTITLE_EXTS = {".srt", ".vtt", ".lrc"}

MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
TS_TOKEN_RE = re.compile(r"[\[\(【]?\s*(\d{1,3}):(\d{2})(?::(\d{2}))?(?:[.,](\d{1,3}))?\s*[\]\)】]?")
ILLEGAL_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
RJ_CODE_RE = re.compile(r"(RJ\d{6,})", re.IGNORECASE)


@dataclass
class Chapter:
    index: int
    start_ms: int
    end_ms: int | None
    title: str

    def duration_ms(self) -> int | None:
        if self.end_ms is None:
            return None
        return max(0, self.end_ms - self.start_ms)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["start_str"] = format_hms_ms(self.start_ms)
        d["end_str"] = format_hms_ms(self.end_ms)
        dur = self.duration_ms()
        d["duration_str"] = format_hms_ms(dur) if dur is not None else "—"
        return d


def format_hms_ms(ms: int | None) -> str:
    if ms is None:
        return "至结尾"
    ms = max(0, int(ms))
    total_sec = ms // 1000
    h, rem = divmod(total_sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _parse_ts_match(m: re.Match) -> int:
    g1, g2, g3, g4 = m.group(1), m.group(2), m.group(3), m.group(4)
    ms = int(g4.ljust(3, "0")[:3]) if g4 else 0
    if g3 is not None:
        h, mi, s = int(g1), int(g2), int(g3)
    else:
        h, mi, s = 0, int(g1), int(g2)
    return ((h * 3600) + (mi * 60) + s) * 1000 + ms


def _unwrap_markdown(line: str) -> str:
    s = line.strip()
    s = re.sub(r"^[-*•]\s+", "", s)
    s = MD_LINK_RE.sub(lambda m: m.group(1), s)
    return s.strip()


def sanitize_filename(name: str, max_len: int = 140) -> str:
    s = ILLEGAL_FILENAME_RE.sub("_", name)
    s = re.sub(r"\s+", " ", s).strip(" ._")
    if not s:
        s = "track"
    if len(s) > max_len:
        s = s[:max_len].rstrip(" ._")
    return s


def make_track_stem(chapter: Chapter, used_stems: set[str] | None = None) -> str:
    """Use exact sanitized metadata/chapter title; add prefix/suffix only on collision."""
    base = sanitize_filename(chapter.title)
    if used_stems is None:
        return base
    cand = base
    if cand.lower() in used_stems:
        cand = f"{chapter.index:02d}_{base}"
    n = 2
    while cand.lower() in used_stems:
        cand = f"{base}_{n}"
        n += 1
    used_stems.add(cand.lower())
    return cand


def resolve_default_split_dir(src_path: Path, default_library_dir: str = "", tag: str = "split") -> Path:
    m = RJ_CODE_RE.search(src_path.stem)
    if m and default_library_dir and Path(default_library_dir).exists():
        return Path(default_library_dir) / m.group(1).upper()
    if m:
        return src_path.parent / m.group(1).upper()
    return src_path.parent / f"{src_path.stem}_{tag}"


def parse_chapters_text(raw_text: str, total_duration_ms: int | None = None) -> list[Chapter]:
    """Parse timestamps from webpage Markdown links, alternating lines, or same-line lists."""
    cleaned_lines = [
        _unwrap_markdown(ln)
        for ln in raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ]
    lines = [ln for ln in cleaned_lines if ln]

    raw_chapters: list[tuple[int, str]] = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        full_m = TS_TOKEN_RE.fullmatch(ln)
        if full_m:
            ts_ms = _parse_ts_match(full_m)
            if i + 1 < n and not TS_TOKEN_RE.fullmatch(lines[i + 1]):
                title = lines[i + 1].strip()
                i += 2
            else:
                title = f"Track {len(raw_chapters) + 1}"
                i += 1
            raw_chapters.append((ts_ms, title))
            continue

        start_m = TS_TOKEN_RE.match(ln)
        if start_m:
            ts_ms = _parse_ts_match(start_m)
            rest = ln[start_m.end() :].lstrip(" -–—:：|\t")
            if not rest and i + 1 < n and not TS_TOKEN_RE.match(lines[i + 1]):
                rest = lines[i + 1].strip()
                i += 2
            else:
                i += 1
            raw_chapters.append((ts_ms, rest or f"Track {len(raw_chapters) + 1}"))
            continue

        matches = list(TS_TOKEN_RE.finditer(ln))
        if matches and matches[-1].end() == len(ln):
            ts_ms = _parse_ts_match(matches[-1])
            title = ln[: matches[-1].start()].rstrip(" -–—:：|\t")
            raw_chapters.append((ts_ms, title or f"Track {len(raw_chapters) + 1}"))
        i += 1

    raw_chapters.sort(key=lambda x: x[0])
    dedup: list[tuple[int, str]] = []
    for ts_ms, title in raw_chapters:
        if dedup and dedup[-1][0] == ts_ms:
            continue
        dedup.append((ts_ms, title))

    chapters: list[Chapter] = []
    for idx, (start_ms, title) in enumerate(dedup, start=1):
        if idx < len(dedup):
            end_ms: int | None = dedup[idx][0]
        else:
            end_ms = total_duration_ms if (total_duration_ms and total_duration_ms > start_ms) else None
        chapters.append(Chapter(index=idx, start_ms=start_ms, end_ms=end_ms, title=title))
    return chapters


def probe_media_info(media_path: Path, ffprobe_exe: Path) -> tuple[int | None, list[Chapter], dict[str, str]]:
    """Read duration, embedded chapters, and useful tags via ffprobe."""
    if not ffprobe_exe.exists() or not media_path.exists():
        return None, [], {}
    cmd = [
        str(ffprobe_exe),
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_chapters",
        str(media_path),
    ]
    res = subprocess.run(cmd, capture_output=True, creationflags=CREATE_NO_WINDOW)
    if res.returncode != 0:
        return None, [], {}
    data = json.loads(res.stdout.decode("utf-8", errors="replace") or "{}")
    fmt = data.get("format") or {}
    dur_str = fmt.get("duration")
    total_ms = int(round(float(dur_str) * 1000)) if dur_str else None

    raw_tags = fmt.get("tags") or {}
    useful_tags = {
        k: str(v).strip()
        for k, v in raw_tags.items()
        if k.lower() in ("title", "album", "artist", "album_artist", "description", "synopsis")
        and str(v).strip()
    }

    chapters: list[Chapter] = []
    for idx, ch in enumerate(data.get("chapters") or [], start=1):
        try:
            s_ms = int(round(float(ch.get("start_time", 0)) * 1000))
            e_ms = int(round(float(ch.get("end_time", 0)) * 1000))
        except (TypeError, ValueError):
            continue
        tags = ch.get("tags") or {}
        title = str(tags.get("title") or tags.get("TITLE") or f"Chapter {idx}").strip()
        chapters.append(
            Chapter(index=idx, start_ms=s_ms, end_ms=e_ms if e_ms > s_ms else None, title=title)
        )
    return total_ms, chapters, useful_tags


def _save_chapters_manifest(
    out_dir: Path,
    source_path: Path,
    chapters: list[Chapter],
    files: list[Path],
    reset_timestamps: bool = True,
    media_tags: dict[str, str] | None = None,
) -> Path:
    manifest_path = out_dir / "chapters.json"
    records = [
        {
            "index": ch.index,
            "start_ms": ch.start_ms,
            "end_ms": ch.end_ms,
            "title": ch.title,
            "filename": fp.name,
            "stem": fp.stem,
        }
        for ch, fp in zip(chapters, files)
    ]
    payload: dict = {
        "source_name": source_path.name,
        "reset_timestamps": reset_timestamps,
        "chapters": records,
    }
    if media_tags:
        payload["tags"] = media_tags
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path


def split_media_by_chapters(
    media_path: Path,
    chapters: list[Chapter],
    out_dir: Path,
    ffmpeg_exe: Path,
    media_tags: dict[str, str] | None = None,
    log_cb: Callable[[str, str], None] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[list[Path], Path]:
    if not ffmpeg_exe.exists():
        raise FileNotFoundError(f"ffmpeg not found: {ffmpeg_exe}")
    if not media_path.exists():
        raise FileNotFoundError(f"Source media not found: {media_path}")
    if not chapters:
        raise ValueError("Chapter list is empty.")

    out_dir.mkdir(parents=True, exist_ok=True)
    is_audio = media_path.suffix.lower() in AUDIO_EXTS

    written_files: list[Path] = []
    used_stems: set[str] = set()
    total = len(chapters)

    for idx, ch in enumerate(chapters, start=1):
        if stop_event and stop_event.is_set():
            raise InterruptedError("Stopped by user")

        out_file = out_dir / f"{make_track_stem(ch, used_stems)}{media_path.suffix}"
        cmd = [
            str(ffmpeg_exe),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{ch.start_ms / 1000.0:.3f}",
            "-i",
            str(media_path),
        ]
        if ch.end_ms is not None and ch.end_ms > ch.start_ms:
            cmd.extend(["-t", f"{(ch.end_ms - ch.start_ms) / 1000.0:.3f}"])
        if is_audio:
            cmd.extend(["-vn", "-c:a", "copy"])
        else:
            cmd.extend(["-c", "copy", "-avoid_negative_ts", "make_zero"])
        cmd.append(str(out_file))

        res = subprocess.run(cmd, capture_output=True, creationflags=CREATE_NO_WINDOW)
        if res.returncode != 0:
            err_msg = res.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Failed splitting track {idx} ({ch.title}): {err_msg}")

        written_files.append(out_file)
        if log_cb:
            sz_mb = out_file.stat().st_size / (1024 * 1024)
            log_cb(
                f"  ✓ [{idx}/{total}] {format_hms_ms(ch.start_ms)} → {format_hms_ms(ch.end_ms)} · {out_file.name} ({sz_mb:.1f} MB)",
                "ok",
            )
        if progress_cb:
            progress_cb(idx, total)

    manifest = _save_chapters_manifest(
        out_dir, media_path, chapters, written_files, reset_timestamps=True, media_tags=media_tags
    )
    return written_files, manifest


def split_subtitle_by_chapters(
    sub_path: Path,
    chapters: list[Chapter],
    out_dir: Path,
    reset_timestamps: bool = True,
    log_cb: Callable[[str, str], None] | None = None,
) -> tuple[list[Path], Path]:
    entries = parse_subtitle_file(sub_path)
    if not entries:
        raise ValueError(f"No valid subtitle entries found in {sub_path.name}")
    if not chapters:
        raise ValueError("Chapter list is empty.")

    out_dir.mkdir(parents=True, exist_ok=True)
    written_files: list[Path] = []
    used_stems: set[str] = set()
    kept_chapters: list[Chapter] = []

    for idx, ch in enumerate(chapters, start=1):
        ch_entries: list[SubEntry] = []
        for e in entries:
            mid = (e.start_ms + e.end_ms) // 2
            if mid >= ch.start_ms and (ch.end_ms is None or mid < ch.end_ms):
                if reset_timestamps:
                    s_ms = max(0, e.start_ms - ch.start_ms)
                    e_ms = max(s_ms + 100, e.end_ms - ch.start_ms)
                else:
                    s_ms, e_ms = e.start_ms, e.end_ms
                ch_entries.append(SubEntry(len(ch_entries) + 1, s_ms, e_ms, e.text))

        stem = make_track_stem(ch, used_stems)
        out_srt = out_dir / f"{stem}.srt"
        if ch_entries:
            parts = [
                f"{i}\n{format_srt_ms(ent.start_ms)} --> {format_srt_ms(ent.end_ms)}\n{ent.text}\n"
                for i, ent in enumerate(ch_entries, start=1)
            ]
            out_srt.write_text("\n".join(parts), encoding="utf-8")
            written_files.append(out_srt)
            kept_chapters.append(ch)
            if log_cb:
                log_cb(f"[{idx}/{len(chapters)}] {out_srt.name} ({len(ch_entries)} cues)", "info")
        elif log_cb:
            log_cb(f"[{idx}/{len(chapters)}] {ch.title} (0 cues, skipped)", "warn")

    manifest = _save_chapters_manifest(
        out_dir, sub_path, kept_chapters, written_files, reset_timestamps=reset_timestamps
    )
    return written_files, manifest


def merge_chapter_subtitles(
    chapters_json_path: Path,
    suffix: str,
    out_base: Path,
    write_vtt: bool = True,
    write_srt: bool = False,
    write_lrc: bool = False,
    write_txt: bool = False,
    log_cb: Callable[[str, str], None] | None = None,
) -> list[Path]:
    if not chapters_json_path.exists():
        raise FileNotFoundError(f"chapters.json not found: {chapters_json_path}")
    data = json.loads(chapters_json_path.read_text(encoding="utf-8"))
    reset_ts = bool(data.get("reset_timestamps", True))
    folder = chapters_json_path.parent

    merged_entries: list[SubEntry] = []
    matched = 0
    for rec in data.get("chapters") or []:
        stem = str(rec.get("stem") or "")
        fname = str(rec.get("filename") or "")
        offset_ms = int(rec.get("start_ms") or 0) if reset_ts else 0
        candidates = [
            folder / f"{stem}{suffix}.vtt",
            folder / f"{fname}{suffix}.vtt" if fname else None,
            folder / f"{stem}{suffix}.srt",
        ]
        cand = next((c for c in candidates if c is not None and c.exists()), None)
        if cand is None:
            if log_cb:
                log_cb(f"Skipped missing subtitle: {stem}{suffix}.vtt/.srt", "warn")
            continue
        sub_list = parse_subtitle_file(cand)
        for e in sub_list:
            merged_entries.append(SubEntry(0, e.start_ms + offset_ms, e.end_ms + offset_ms, e.text))
        matched += 1
        if log_cb:
            log_cb(f"Merged: {cand.name} ({len(sub_list)} cues, +{format_hms_ms(offset_ms)})", "info")

    if not merged_entries:
        raise ValueError(f"No matching .vtt/.srt files found for suffix '{suffix}' in {folder}")

    merged_entries.sort(key=lambda x: (x.start_ms, x.end_ms))
    for i, e in enumerate(merged_entries, start=1):
        e.index = i

    written = write_subtitle_outputs(
        entries=merged_entries,
        translations=[e.text for e in merged_entries],
        out_base=out_base,
        style="zh_only",
        write_vtt=write_vtt,
        write_srt=write_srt,
        write_lrc=write_lrc,
        write_txt=write_txt,
    )
    if log_cb:
        log_cb(f"Merged {matched} tracks ({len(merged_entries)} cues total).", "ok")
    return written
