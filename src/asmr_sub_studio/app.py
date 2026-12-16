"""FastAPI web application for ASMR Sub Studio."""

from __future__ import annotations

import asyncio
import json
import os
import queue
import shutil
import string
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from asmr_sub_studio import __version__
from asmr_sub_studio.config import (
    AppSettings,
    check_environment,
    default_transcribe_backend,
    load_settings,
    save_settings,
)
from asmr_sub_studio.core.chapters import (
    AUDIO_EXTS,
    SUBTITLE_EXTS,
    VIDEO_EXTS,
    Chapter,
    format_hms_ms,
    merge_chapter_subtitles,
    parse_chapters_text,
    probe_media_info,
    resolve_default_split_dir,
    split_media_by_chapters,
    split_subtitle_by_chapters,
)
from asmr_sub_studio.core.transcriber import (
    TranscribeRequest,
    collect_media_files,
    get_transcriber_backend,
    resolve_transcribe_model_path,
)
from asmr_sub_studio.core.translator import (
    DEFAULT_GENERAL_PROMPTS,
    LlamaServerManager,
    SubtitleTranslator,
    format_vtt_ms,
    http_json,
    parse_subtitle_file,
)
from asmr_sub_studio.tasks import TaskManager, TaskRecord

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SettingsUpdatePayload(BaseModel):
    settings: dict[str, Any] = Field(default_factory=dict)
    new_api_key: str | None = None
    clear_api_key: bool = False


class ProbeMediaPayload(BaseModel):
    path: str


class ProbeBatchPayload(BaseModel):
    paths: list[str]


class ParseChaptersPayload(BaseModel):
    text: str
    total_duration_ms: int | None = None


class ChapterItemPayload(BaseModel):
    index: int
    start_ms: int
    end_ms: int | None = None
    title: str


class SplitMediaPayload(BaseModel):
    source_path: str
    output_dir: str = ""
    chapters: list[ChapterItemPayload]
    media_tags: dict[str, str] = Field(default_factory=dict)


class SplitSubtitlePayload(BaseModel):
    source_path: str
    output_dir: str = ""
    chapters: list[ChapterItemPayload]
    reset_timestamps: bool = True


class MergeSubtitlesPayload(BaseModel):
    chapters_json_path: str
    suffix: str = ""
    write_vtt: bool = True
    write_srt: bool = False
    write_lrc: bool = False
    write_txt: bool = False


class TranscribePayload(BaseModel):
    inputs: list[str]
    backend: str = Field(default_factory=default_transcribe_backend)
    model_preset: str = "whisper_ja"
    custom_model_path: str = ""
    task: str = "transcribe"
    mode: str = "gpu_standard"
    sub_formats: list[str] = Field(default_factory=lambda: ["srt"])
    output_dir: str = ""
    overwrite: bool = False
    max_batch_size: int = 8


class TranslateTestPayload(BaseModel):
    engine: str = "deepseek"
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-flash"
    new_api_key: str | None = None
    enable_thinking: bool = False
    gguf_path: str = ""
    llama_port: int = 8080


class TranslateStartPayload(BaseModel):
    inputs: list[str]
    engine: str = "deepseek"
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-flash"
    new_api_key: str | None = None
    prompt_mode: str = "general_json"
    custom_system_prompt: str = ""
    glossary: str = ""
    enable_thinking: bool = False
    full_track_context: bool = True
    batch_size: int = 15
    context_size: int = 6
    output_style: str = "zh_only"
    suffix: str = ""
    output_dir: str = ""
    formats: list[str] = Field(default_factory=lambda: ["vtt"])
    cleanup_src_srt: bool = True
    resume: bool = True
    gguf_path: str = ""
    llama_port: int = 8080
    llama_auto_stop: bool = True


class PipelineStartPayload(BaseModel):
    source_path: str
    output_dir: str = ""
    chapters: list[ChapterItemPayload]
    media_tags: dict[str, str] = Field(default_factory=dict)
    transcribe_backend: str = Field(default_factory=default_transcribe_backend)
    transcribe_model_preset: str = "whisper_ja"
    transcribe_custom_model: str = ""
    transcribe_mode: str = "gpu_standard"
    translate_engine: str = "deepseek"
    translate_base_url: str = "https://api.deepseek.com/v1"
    translate_model: str = "deepseek-flash"
    new_api_key: str | None = None
    custom_system_prompt: str = ""
    glossary: str = ""
    enable_thinking: bool = False
    full_track_context: bool = True
    batch_size: int = 15
    context_size: int = 6
    output_style: str = "zh_only"
    formats: list[str] = Field(default_factory=lambda: ["vtt"])
    llama_auto_stop: bool = True


class BatchPipelineItem(BaseModel):
    source_path: str
    output_dir: str = ""
    chapters: list[ChapterItemPayload]
    media_tags: dict[str, str] = Field(default_factory=dict)


class BatchPipelinePayload(BaseModel):
    mode: str = "pipeline"  # pipeline | split
    items: list[BatchPipelineItem]
    transcribe_backend: str = Field(default_factory=default_transcribe_backend)
    transcribe_model_preset: str = "whisper_ja"
    transcribe_custom_model: str = ""
    transcribe_mode: str = "gpu_standard"
    translate_engine: str = "deepseek"
    translate_base_url: str = "https://api.deepseek.com/v1"
    translate_model: str = "deepseek-flash"
    new_api_key: str | None = None
    custom_system_prompt: str = ""
    glossary: str = ""
    enable_thinking: bool = False
    full_track_context: bool = True
    batch_size: int = 15
    context_size: int = 6
    output_style: str = "zh_only"
    formats: list[str] = Field(default_factory=lambda: ["vtt"])
    llama_auto_stop: bool = True


class OpenPathPayload(BaseModel):
    path: str


def _collect_subtitle_files(raw_inputs: list[str]) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()
    for item in raw_inputs:
        p = Path(item.strip().strip('"'))
        if not p.exists():
            continue
        if p.is_dir():
            found = sorted(p.glob("*.srt"))
            if not found:
                found = sorted(list(p.glob("*.vtt")) + list(p.glob("*.lrc")))
            for fp in found:
                k = str(fp.resolve())
                if k not in seen:
                    seen.add(k)
                    out.append(fp)
        elif p.suffix.lower() in SUBTITLE_EXTS:
            k = str(p.resolve())
            if k not in seen:
                seen.add(k)
                out.append(p)
    return out


def create_app() -> FastAPI:
    task_manager = TaskManager()
    llama_manager = LlamaServerManager()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        task_manager.cancel_all()
        llama_manager.stop()

    app = FastAPI(title="ASMR Sub Studio", version=__version__, lifespan=lifespan)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        index_html = STATIC_DIR / "index.html"
        if not index_html.exists():
            raise HTTPException(status_code=404, detail="Frontend assets not found")
        return FileResponse(str(index_html))

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__}

    # ------------------------------------------------------------------
    # Settings & Environment
    # ------------------------------------------------------------------
    @app.get("/api/settings")
    def get_settings_api():
        s = load_settings()
        return {
            "settings": s.to_public_dict(),
            "env": check_environment(s),
            "default_prompts": DEFAULT_GENERAL_PROMPTS,
        }

    @app.put("/api/settings")
    def update_settings_api(payload: SettingsUpdatePayload):
        current = load_settings()
        merged = current.model_dump()
        for k, v in payload.settings.items():
            if k in AppSettings.model_fields and k != "translate_api_key":
                merged[k] = v
        if payload.clear_api_key:
            merged["translate_api_key"] = ""
        elif payload.new_api_key and payload.new_api_key.strip():
            merged["translate_api_key"] = payload.new_api_key.strip()

        updated = AppSettings(**merged)
        save_settings(updated)
        return {
            "settings": updated.to_public_dict(),
            "env": check_environment(updated),
        }

    # ------------------------------------------------------------------
    # Cross-Platform Local Filesystem Browser, OS Open & Preview
    # ------------------------------------------------------------------
    def _build_fs_shortcuts() -> list[dict[str, str]]:
        shortcuts: list[dict[str, str]] = []
        seen: set[str] = set()

        def _add(label: str, p: Path, icon: str) -> None:
            try:
                if p.exists() and p.is_dir():
                    resolved = str(p.resolve())
                    if resolved not in seen:
                        seen.add(resolved)
                        shortcuts.append({"label": label, "path": str(p), "icon": icon})
            except OSError:
                pass

        s = load_settings()
        if s.default_library_dir:
            _add("作品库", Path(s.default_library_dir), "Library")
        home = Path.home()
        _add("主目录", home, "Home")
        _add("桌面", home / "Desktop", "Monitor")
        _add("下载", home / "Downloads", "Download")
        _add("音乐", home / "Music", "Music")
        if sys.platform == "win32":
            for letter in string.ascii_uppercase:
                dp = Path(f"{letter}:\\")
                if dp.exists():
                    shortcuts.append({"label": f"磁盘 ({letter}:)", "path": str(dp), "icon": "HardDrive"})
        return shortcuts

    @app.get("/api/fs/list")
    def list_filesystem(path: str = Query(default="")):
        target = path.strip().strip('"')
        shortcuts = _build_fs_shortcuts()
        if not target:
            if sys.platform == "win32":
                drives = []
                for letter in string.ascii_uppercase:
                    dp = Path(f"{letter}:\\")
                    if dp.exists():
                        drives.append({"name": f"{letter}:\\", "path": str(dp), "is_dir": True, "size": 0, "ext": ""})
                return {
                    "current": "",
                    "parent": "",
                    "home": str(Path.home()),
                    "shortcuts": shortcuts,
                    "entries": drives,
                }
            target = str(Path.home())

        p = Path(target)
        if p.exists() and p.is_file():
            p = p.parent
        if not p.exists() or not p.is_dir():
            raise HTTPException(status_code=400, detail=f"目录不存在：{target}")

        parent = str(p.parent) if p.parent != p else ("" if sys.platform == "win32" else "/")
        entries: list[dict[str, Any]] = []
        try:
            for item in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
                try:
                    is_dir = item.is_dir()
                    size = 0 if is_dir else item.stat().st_size
                    ext = "" if is_dir else item.suffix.lower()
                    entries.append(
                        {"name": item.name, "path": str(item), "is_dir": is_dir, "size": size, "ext": ext}
                    )
                except OSError:
                    continue
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=f"无权限访问：{target}") from exc

        return {
            "current": str(p),
            "parent": parent,
            "home": str(Path.home()),
            "shortcuts": shortcuts,
            "entries": entries[:500],
        }

    @app.post("/api/fs/open")
    def open_in_file_manager(payload: OpenPathPayload):
        p = Path(payload.path.strip().strip('"'))
        if not p.exists():
            raise HTTPException(status_code=400, detail=f"路径不存在：{p}")
        try:
            if sys.platform == "win32":
                if p.is_file():
                    subprocess.Popen(["explorer", f"/select,{p}"])
                else:
                    os.startfile(str(p))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                if p.is_file():
                    subprocess.Popen(["open", "-R", str(p)])
                else:
                    subprocess.Popen(["open", str(p)])
            else:
                target_dir = p.parent if p.is_file() else p
                subprocess.Popen(["xdg-open", str(target_dir)])
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"无法打开目录：{exc}") from exc
        return {"ok": True, "path": str(p)}

    @app.get("/api/preview/subtitle")
    def preview_subtitle(path: str = Query(...)):
        p = Path(path.strip().strip('"'))
        if not p.exists() or not p.is_file():
            raise HTTPException(status_code=404, detail=f"字幕文件不存在：{p}")
        if p.suffix.lower() not in (SUBTITLE_EXTS | {".txt"}):
            raise HTTPException(status_code=400, detail="仅支持预览 .vtt / .srt / .lrc / .txt 文件")

        cues: list[dict[str, Any]] = []
        if p.suffix.lower() == ".txt":
            raw_lines = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            cues = [
                {"index": i, "start_ms": 0, "end_ms": 0, "start_str": "", "end_str": "", "text": ln}
                for i, ln in enumerate(raw_lines[:1500], start=1)
            ]
        else:
            parsed = parse_subtitle_file(p)
            cues = [
                {
                    "index": e.index,
                    "start_ms": e.start_ms,
                    "end_ms": e.end_ms,
                    "start_str": format_vtt_ms(e.start_ms),
                    "end_str": format_vtt_ms(e.end_ms),
                    "text": e.text,
                }
                for e in parsed
            ]

        companion_audio: str | None = None
        media_exts = AUDIO_EXTS | VIDEO_EXTS
        for ext in sorted(media_exts):
            cand = p.with_suffix(ext)
            if cand.exists() and cand.is_file():
                companion_audio = str(cand)
                break
        if companion_audio is None:
            # Handle suffixed subtitles like `01_track_deepseek.vtt` matching `01_track.m4a`
            stem_lower = p.stem.lower()
            try:
                for sibling in p.parent.iterdir():
                    if (
                        sibling.is_file()
                        and sibling.suffix.lower() in media_exts
                        and stem_lower.startswith(sibling.stem.lower())
                    ):
                        companion_audio = str(sibling)
                        break
            except OSError:
                pass

        return {
            "path": str(p),
            "name": p.name,
            "format": p.suffix.lower().lstrip("."),
            "cue_count": len(cues),
            "cues": cues,
            "companion_audio": companion_audio,
        }

    @app.get("/api/preview/media")
    def preview_media(path: str = Query(...)):
        p = Path(path.strip().strip('"'))
        if not p.exists() or not p.is_file():
            raise HTTPException(status_code=404, detail=f"媒体文件不存在：{p}")
        if p.suffix.lower() not in (AUDIO_EXTS | VIDEO_EXTS):
            raise HTTPException(status_code=400, detail="不支持预览该媒体格式")
        return FileResponse(str(p))

    # ------------------------------------------------------------------
    # Chapters: Probe, Parse, Split & Merge
    # ------------------------------------------------------------------
    @app.post("/api/chapters/probe")
    def probe_chapters_api(payload: ProbeMediaPayload):
        p = Path(payload.path.strip().strip('"'))
        if not p.exists() or not p.is_file():
            raise HTTPException(status_code=400, detail=f"文件不存在：{p}")
        s = load_settings()
        ffprobe = Path(s.resolved_ffprobe()) if s.resolved_ffprobe() else Path()
        dur_ms, chs, tags = probe_media_info(p, ffprobe)
        suggested_dir = resolve_default_split_dir(p, s.default_library_dir)
        return {
            "path": str(p),
            "name": p.name,
            "duration_ms": dur_ms,
            "duration_str": format_hms_ms(dur_ms) if dur_ms else "",
            "chapters": [c.to_dict() for c in chs],
            "tags": tags,
            "suggested_output_dir": str(suggested_dir),
        }

    @app.post("/api/chapters/probe-batch")
    def probe_chapters_batch_api(payload: ProbeBatchPayload):
        raw_paths = [Path(x.strip().strip('"')) for x in payload.paths if x.strip()]
        media_files = collect_media_files([p for p in raw_paths if p.exists()])
        if not media_files:
            raise HTTPException(status_code=400, detail="未找到可处理的音视频文件。")
        s = load_settings()
        ffprobe = Path(s.resolved_ffprobe()) if s.resolved_ffprobe() else Path()
        items: list[dict[str, Any]] = []
        for p in media_files[:100]:
            try:
                dur_ms, chs, tags = probe_media_info(p, ffprobe)
                suggested_dir = resolve_default_split_dir(p, s.default_library_dir)
                items.append(
                    {
                        "path": str(p),
                        "name": p.name,
                        "duration_ms": dur_ms,
                        "duration_str": format_hms_ms(dur_ms) if dur_ms else "",
                        "chapters": [c.to_dict() for c in chs],
                        "tags": tags,
                        "suggested_output_dir": str(suggested_dir),
                        "error": "",
                    }
                )
            except Exception as exc:
                items.append(
                    {
                        "path": str(p),
                        "name": p.name,
                        "duration_ms": None,
                        "duration_str": "",
                        "chapters": [],
                        "tags": {},
                        "suggested_output_dir": "",
                        "error": str(exc),
                    }
                )
        return {"items": items}

    @app.post("/api/chapters/parse")
    def parse_chapters_api(payload: ParseChaptersPayload):
        chs = parse_chapters_text(payload.text, total_duration_ms=payload.total_duration_ms)
        return {"chapters": [c.to_dict() for c in chs]}

    @app.post("/api/chapters/split-media")
    def split_media_api(payload: SplitMediaPayload):
        src = Path(payload.source_path.strip().strip('"'))
        if not src.exists():
            raise HTTPException(status_code=400, detail=f"源文件不存在：{src}")
        s = load_settings()
        ffmpeg = Path(s.resolved_ffmpeg()) if s.resolved_ffmpeg() else Path()
        if not ffmpeg.exists():
            raise HTTPException(status_code=400, detail="未检测到 ffmpeg，请在「环境设置」配置路径或安装 ffmpeg。")
        out_dir = (
            Path(payload.output_dir.strip())
            if payload.output_dir.strip()
            else resolve_default_split_dir(src, s.default_library_dir)
        )
        chs = [Chapter(c.index, c.start_ms, c.end_ms, c.title) for c in payload.chapters]

        def _work(rec: TaskRecord) -> dict[str, Any]:
            rec.add_log(f"开始无损拆分 {src.name} → {out_dir}", "info")
            files, manifest = split_media_by_chapters(
                media_path=src,
                chapters=chs,
                out_dir=out_dir,
                ffmpeg_exe=ffmpeg,
                media_tags=payload.media_tags,
                log_cb=rec.add_log,
                progress_cb=lambda cur, tot: rec.set_progress(
                    cur, tot, detail=f"已拆分 {cur}/{tot} 轨"
                ),
                stop_event=rec.stop_event,
            )
            rec.add_log(f"✔ 无损拆分完成：共 {len(files)} 轨（清单 {manifest.name}）", "ok")
            return {"outputs": files, "output_dir": out_dir}

        rec = task_manager.start("split", f"无损分轨：{src.name}", _work)
        return {"task_id": rec.task_id, "output_dir": str(out_dir)}

    @app.post("/api/chapters/split-subtitle")
    def split_subtitle_api(payload: SplitSubtitlePayload):
        src = Path(payload.source_path.strip().strip('"'))
        if not src.exists():
            raise HTTPException(status_code=400, detail=f"字幕文件不存在：{src}")
        s = load_settings()
        out_dir = (
            Path(payload.output_dir.strip())
            if payload.output_dir.strip()
            else resolve_default_split_dir(src, s.default_library_dir, tag="字幕分轨")
        )
        chs = [Chapter(c.index, c.start_ms, c.end_ms, c.title) for c in payload.chapters]
        files, manifest = split_subtitle_by_chapters(
            sub_path=src, chapters=chs, out_dir=out_dir, reset_timestamps=payload.reset_timestamps
        )
        return {"files": [str(f) for f in files], "manifest": str(manifest), "output_dir": str(out_dir)}

    @app.post("/api/chapters/merge")
    def merge_subtitles_api(payload: MergeSubtitlesPayload):
        manifest = Path(payload.chapters_json_path.strip().strip('"'))
        if manifest.is_dir():
            manifest = manifest / "chapters.json"
        if not manifest.exists():
            raise HTTPException(status_code=400, detail=f"未找到 chapters.json：{manifest}")
        suffix = payload.suffix.strip()
        out_base = manifest.parent.parent / f"{manifest.parent.name}_合并{suffix}"
        written = merge_chapter_subtitles(
            chapters_json_path=manifest,
            suffix=suffix,
            out_base=out_base,
            write_vtt=payload.write_vtt,
            write_srt=payload.write_srt,
            write_lrc=payload.write_lrc,
            write_txt=payload.write_txt,
        )
        return {"outputs": [str(w) for w in written]}

    # ------------------------------------------------------------------
    # Transcription
    # ------------------------------------------------------------------
    @app.post("/api/transcribe/start")
    def start_transcribe_api(payload: TranscribePayload):
        inputs = [Path(p.strip().strip('"')) for p in payload.inputs if p.strip()]
        valid = [p for p in inputs if p.exists()]
        if not valid:
            raise HTTPException(status_code=400, detail="请至少提供一个有效的音视频文件或文件夹路径。")

        s = load_settings()
        model_path = resolve_transcribe_model_path(
            backend=payload.backend,
            model_preset=payload.model_preset,
            custom_model_path=payload.custom_model_path,
            whisper_ja_model_dir=s.whisper_ja_model_dir,
        )

        req = TranscribeRequest(
            inputs=valid,
            backend=payload.backend,
            model_path=model_path,
            task=payload.task,
            mode=payload.mode,
            sub_formats=payload.sub_formats or ["srt"],
            output_dir=payload.output_dir.strip(),
            overwrite=payload.overwrite,
            max_batch_size=payload.max_batch_size,
            infer_exe=s.infer_exe,
        )

        def _work(rec: TaskRecord) -> dict[str, Any]:
            if llama_manager.process is not None:
                rec.add_log("检测到本地翻译模型占用显存，已先自动关闭释放显存。", "warn")
                llama_manager.stop()
            backend = get_transcriber_backend(req.backend)
            outputs = backend.run(
                req,
                log_cb=rec.add_log,
                stop_event=rec.stop_event,
                progress_cb=lambda pct, detail: rec.set_progress(
                    int(round(pct)), 100, detail=detail, percent=pct
                ),
            )
            rec.add_log(f"✔ 转录完成，共生成 {len(outputs)} 个字幕文件。", "ok")
            out_dir = req.output_dir or (str(valid[0]) if valid[0].is_dir() else str(valid[0].parent))
            return {"outputs": outputs, "output_dir": out_dir}

        rec = task_manager.start("transcribe", f"音视频转录（{len(valid)} 项）", _work)
        return {"task_id": rec.task_id}

    # ------------------------------------------------------------------
    # Translation
    # ------------------------------------------------------------------
    @app.post("/api/translate/stop-llama")
    def stop_llama_api():
        llama_manager.stop()
        return {"status": "stopped"}

    @app.post("/api/translate/test")
    def test_translate_api(payload: TranslateTestPayload):
        s = load_settings()
        if payload.engine == "sakura_local":
            llama_exe = Path(s.resolved_llama_server()) if s.resolved_llama_server() else Path()
            gguf = Path(payload.gguf_path.strip() or s.sakura_gguf_path)
            llama_manager.port = payload.llama_port
            llama_manager.ensure_started(model_path=gguf, server_exe=llama_exe)
            base_url = llama_manager.base_url
            model_name = gguf.stem
            api_key = ""
        else:
            base_url = payload.base_url.strip().rstrip("/")
            model_name = payload.model.strip()
            api_key = (payload.new_api_key or "").strip() or s.effective_api_key()
            if payload.engine == "deepseek" and not api_key:
                raise HTTPException(status_code=400, detail="请先配置 DeepSeek API Key。")

        req_body: dict[str, Any] = {
            "model": model_name,
            "messages": [{"role": "user", "content": "将下面的日文文本翻译成中文：おはよう、よく眠れた？"}],
            "temperature": 0.1,
            "max_tokens": 256 if payload.enable_thinking else 64,
        }
        if "deepseek" in base_url.lower() or "deepseek" in model_name.lower():
            req_body["thinking"] = {"type": "enabled" if payload.enable_thinking else "disabled"}

        try:
            resp = http_json(f"{base_url}/chat/completions", payload=req_body, api_key=api_key, timeout=60.0)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"接口测试失败：{exc}") from exc

        reply = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content", "").strip()
        return {"ok": True, "reply": reply, "usage": resp.get("usage") or {}}

    @app.post("/api/translate/start")
    def start_translate_api(payload: TranslateStartPayload):
        files = _collect_subtitle_files(payload.inputs)
        if not files:
            raise HTTPException(status_code=400, detail="未找到可翻译的字幕文件（.srt / .vtt / .lrc）。")
        if not payload.formats:
            raise HTTPException(status_code=400, detail="请至少选择一种输出字幕格式。")

        s = load_settings()
        api_key = (payload.new_api_key or "").strip() or s.effective_api_key()
        if payload.engine == "deepseek" and not api_key:
            raise HTTPException(status_code=400, detail="请先在「环境设置」或本页填写 DeepSeek API Key。")

        ffprobe = Path(s.resolved_ffprobe()) if s.resolved_ffprobe() else None
        llama_exe = Path(s.resolved_llama_server()) if s.resolved_llama_server() else Path()
        gguf = Path(payload.gguf_path.strip() or s.sakura_gguf_path)

        def _work(rec: TaskRecord) -> dict[str, Any]:
            try:
                if payload.engine == "sakura_local":
                    llama_manager.port = payload.llama_port
                    ok = llama_manager.ensure_started(
                        model_path=gguf,
                        server_exe=llama_exe,
                        log_cb=rec.add_log,
                        stop_event=rec.stop_event,
                    )
                    if not ok:
                        raise InterruptedError("已取消启动本地模型")
                    base_url = llama_manager.base_url
                    model_name = gguf.stem
                    prompt_mode = "sakura_v2"
                    eff_key = ""
                else:
                    base_url = payload.base_url.strip().rstrip("/")
                    model_name = payload.model.strip()
                    prompt_mode = payload.prompt_mode
                    eff_key = api_key

                file_idx_holder = [0]
                n_files = max(1, len(files))

                def _tl_batch_progress(d: int, tot: int, eta: float, stats: dict[str, int]) -> None:
                    file_frac = (d / tot) if tot > 0 else 0.0
                    overall_pct = ((file_idx_holder[0] + file_frac) / n_files) * 100.0
                    prefix = f"第 {file_idx_holder[0] + 1}/{n_files} 轨 · " if n_files > 1 else ""
                    rec.set_progress(
                        d,
                        tot,
                        eta_s=eta,
                        usage_stats=stats,
                        detail=f"{prefix}{d}/{tot} 句",
                        percent=min(99.5, overall_pct),
                    )

                tr = SubtitleTranslator(
                    base_url=base_url,
                    model_name=model_name,
                    api_key=eff_key,
                    prompt_mode=prompt_mode,
                    glossary=payload.glossary,
                    custom_system_prompt=payload.custom_system_prompt,
                    batch_size=payload.batch_size,
                    context_size=payload.context_size,
                    enable_thinking=payload.enable_thinking,
                    full_track_context=payload.full_track_context,
                    ffprobe_exe=ffprobe,
                    log_cb=rec.add_log,
                    progress_cb=_tl_batch_progress,
                    stop_event=rec.stop_event,
                )

                write_vtt = "vtt" in payload.formats
                write_srt = "srt" in payload.formats
                write_lrc = "lrc" in payload.formats
                write_txt = "txt" in payload.formats
                suffix = payload.suffix.strip()
                out_dir_str = payload.output_dir.strip()

                all_written: list[Path] = []
                for idx, fp in enumerate(files, start=1):
                    file_idx_holder[0] = idx - 1
                    rec.add_log(f"▶ [{idx}/{len(files)}] 开始翻译：{fp.name}", "info")
                    target_dir = Path(out_dir_str) if out_dir_str else fp.parent
                    out_base = target_dir / f"{fp.stem}{suffix}"
                    written = tr.translate_file(
                        input_path=fp,
                        output_base=out_base,
                        style=payload.output_style,
                        write_vtt=write_vtt,
                        write_srt=write_srt,
                        write_lrc=write_lrc,
                        write_txt=write_txt,
                        resume=payload.resume,
                    )
                    all_written.extend(written)
                    if payload.cleanup_src_srt and write_vtt and not write_srt and fp.suffix.lower() == ".srt":
                        try:
                            fp.unlink()
                            rec.add_log(f"已清理中间日文：{fp.name}", "info")
                        except OSError:
                            pass

                rec.add_log("✔ 全部翻译完成！" + tr.format_usage_summary(), "ok")
                out_dir = out_dir_str or str(files[0].parent)
                return {"outputs": all_written, "output_dir": out_dir, "usage_stats": tr.usage_stats}
            finally:
                if payload.engine == "sakura_local" and payload.llama_auto_stop:
                    llama_manager.stop()
                    rec.add_log("已自动关闭本地 llama-server 释放显存。", "info")

        rec = task_manager.start("translate", f"字幕翻译（{len(files)} 个文件 · {payload.engine}）", _work)
        return {"task_id": rec.task_id}

    # ------------------------------------------------------------------
    # One-Click Full Pipeline: Split -> Transcribe JA -> Translate -> Clean
    # ------------------------------------------------------------------
    @app.post("/api/pipeline/start")
    def start_pipeline_api(payload: PipelineStartPayload):
        src = Path(payload.source_path.strip().strip('"'))
        if not src.exists():
            raise HTTPException(status_code=400, detail=f"源文件不存在：{src}")
        s = load_settings()
        ffmpeg = Path(s.resolved_ffmpeg()) if s.resolved_ffmpeg() else Path()
        if not ffmpeg.exists():
            raise HTTPException(status_code=400, detail="未检测到 ffmpeg。")
        api_key = (payload.new_api_key or "").strip() or s.effective_api_key()
        if payload.translate_engine == "deepseek" and not api_key:
            raise HTTPException(status_code=400, detail="请先配置 DeepSeek API Key。")

        out_dir = (
            Path(payload.output_dir.strip())
            if payload.output_dir.strip()
            else resolve_default_split_dir(src, s.default_library_dir)
        )
        chs = [Chapter(c.index, c.start_ms, c.end_ms, c.title) for c in payload.chapters]
        ffprobe = Path(s.resolved_ffprobe()) if s.resolved_ffprobe() else None
        llama_exe = Path(s.resolved_llama_server()) if s.resolved_llama_server() else Path()
        gguf = Path(s.sakura_gguf_path)

        def _work(rec: TaskRecord) -> dict[str, Any]:
            ja_tmp = out_dir / "_ja_srt"
            try:
                # 1. Lossless Split (0% -> 15%)
                rec.set_stage("split", 1, 3, detail=f"步骤 1/3 无损分轨（0/{len(chs)} 轨）")
                rec.add_log(f"━━ 步骤 1/3 · 无损分轨：{src.name}（{len(chs)} 轨）━━", "info")
                split_files, manifest = split_media_by_chapters(
                    media_path=src,
                    chapters=chs,
                    out_dir=out_dir,
                    ffmpeg_exe=ffmpeg,
                    media_tags=payload.media_tags,
                    log_cb=rec.add_log,
                    progress_cb=lambda cur, tot: rec.set_progress(
                        cur,
                        tot,
                        detail=f"步骤 1/3 无损分轨 · {cur}/{tot} 轨",
                        percent=(cur / max(1, tot)) * 15.0,
                    ),
                    stop_event=rec.stop_event,
                )

                # 2. Transcribe Japanese to temp _ja_srt (15% -> 50%)
                rec.set_stage("transcribe", 2, 3, detail=f"步骤 2/3 日文转录（共 {len(split_files)} 轨）")
                rec.set_progress(0, len(split_files), detail=f"步骤 2/3 准备转录（共 {len(split_files)} 轨）", percent=15.0)
                rec.add_log(f"━━ 步骤 2/3 · 日文转录（共 {len(split_files)} 轨）━━", "info")
                ja_tmp.mkdir(parents=True, exist_ok=True)
                model_path = resolve_transcribe_model_path(
                    backend=payload.transcribe_backend,
                    model_preset=payload.transcribe_model_preset,
                    custom_model_path=payload.transcribe_custom_model,
                    whisper_ja_model_dir=s.whisper_ja_model_dir,
                )

                t_req = TranscribeRequest(
                    inputs=[out_dir],
                    backend=payload.transcribe_backend,
                    model_path=model_path,
                    task="transcribe",
                    mode=payload.transcribe_mode,
                    sub_formats=["srt"],
                    output_dir=str(ja_tmp),
                    overwrite=True,
                    infer_exe=s.infer_exe,
                )

                get_transcriber_backend(t_req.backend).run(
                    t_req,
                    log_cb=rec.add_log,
                    stop_event=rec.stop_event,
                    progress_cb=lambda pct, detail: rec.set_progress(
                        int(round(pct)),
                        100,
                        detail=f"步骤 2/3 {detail}",
                        percent=15.0 + (pct / 100.0) * 35.0,
                    ),
                )

                ja_srts = sorted(ja_tmp.rglob("*.srt"))
                if not ja_srts:
                    raise RuntimeError("转录阶段未生成任何日文 .srt 文件。")
                # Copy chapters.json alongside temp srts so metadata auto-injects
                shutil.copy2(manifest, ja_srts[0].parent / "chapters.json")

                # 3. Translate each track to target VTT in out_dir (50% -> 100%)
                rec.set_stage("translate", 3, 3, detail=f"步骤 3/3 AI 翻译（共 {len(ja_srts)} 轨）")
                rec.set_progress(0, len(ja_srts), detail="步骤 3/3 AI 翻译准备中...", percent=50.0)
                rec.add_log(f"━━ 步骤 3/3 · AI 翻译（共 {len(ja_srts)} 轨）━━", "info")
                if payload.translate_engine == "sakura_local":
                    llama_manager.port = s.llama_port
                    llama_manager.ensure_started(
                        model_path=gguf,
                        server_exe=llama_exe,
                        log_cb=rec.add_log,
                        stop_event=rec.stop_event,
                    )
                    base_url = llama_manager.base_url
                    model_name = gguf.stem
                    prompt_mode = "sakura_v2"
                    eff_key = ""
                else:
                    base_url = payload.translate_base_url.strip().rstrip("/")
                    model_name = payload.translate_model.strip()
                    prompt_mode = "general_json"
                    eff_key = api_key

                track_idx_holder = [0]
                n_tracks = max(1, len(ja_srts))

                def _tl_progress(d: int, tot: int, eta: float, stats: dict[str, int]) -> None:
                    track_frac = (d / tot) if tot > 0 else 0.0
                    overall_frac = (track_idx_holder[0] + track_frac) / n_tracks
                    pct = 50.0 + overall_frac * 50.0
                    rec.set_progress(
                        d,
                        tot,
                        eta_s=eta,
                        usage_stats=stats,
                        detail=f"步骤 3/3 AI 翻译 · 第 {track_idx_holder[0] + 1}/{n_tracks} 轨 ({d}/{tot} 句)",
                        percent=min(99.5, pct),
                    )

                tr = SubtitleTranslator(
                    base_url=base_url,
                    model_name=model_name,
                    api_key=eff_key,
                    prompt_mode=prompt_mode,
                    glossary=payload.glossary,
                    custom_system_prompt=payload.custom_system_prompt,
                    batch_size=payload.batch_size,
                    context_size=payload.context_size,
                    enable_thinking=payload.enable_thinking,
                    full_track_context=payload.full_track_context,
                    ffprobe_exe=ffprobe,
                    log_cb=rec.add_log,
                    progress_cb=_tl_progress,
                    stop_event=rec.stop_event,
                )

                all_written: list[Path] = []
                for idx, fp in enumerate(ja_srts, start=1):
                    track_idx_holder[0] = idx - 1
                    rec.add_log(f"▶ [{idx}/{len(ja_srts)}] 开始翻译：{fp.stem}", "info")
                    written = tr.translate_file(
                        input_path=fp,
                        output_base=out_dir / fp.stem,
                        style=payload.output_style,
                        write_vtt="vtt" in payload.formats,
                        write_srt="srt" in payload.formats,
                        write_lrc="lrc" in payload.formats,
                        write_txt="txt" in payload.formats,
                        resume=True,
                    )
                    all_written.extend(written)

                rec.add_log("✔ 一条龙全流程完成！" + tr.format_usage_summary(), "ok")
                return {"outputs": all_written, "output_dir": out_dir, "usage_stats": tr.usage_stats}
            finally:
                shutil.rmtree(ja_tmp, ignore_errors=True)
                if payload.translate_engine == "sakura_local" and payload.llama_auto_stop:
                    llama_manager.stop()

        rec = task_manager.start("pipeline", f"一条龙处理：{src.name}", _work)
        return {"task_id": rec.task_id, "output_dir": str(out_dir)}

    @app.post("/api/pipeline/batch")
    def start_batch_pipeline_api(payload: BatchPipelinePayload):
        if not payload.items:
            raise HTTPException(status_code=400, detail="批量任务列表不能为空。")
        mode = payload.mode if payload.mode in ("pipeline", "split") else "pipeline"
        s = load_settings()
        ffmpeg = Path(s.resolved_ffmpeg()) if s.resolved_ffmpeg() else Path()
        if not ffmpeg.exists():
            raise HTTPException(status_code=400, detail="未检测到 ffmpeg，请在「环境设置」配置路径或安装 ffmpeg。")
        api_key = (payload.new_api_key or "").strip() or s.effective_api_key()
        if mode == "pipeline" and payload.translate_engine == "deepseek" and not api_key:
            raise HTTPException(status_code=400, detail="请先配置 DeepSeek API Key。")

        validated: list[tuple[Path, Path, list[Chapter], dict[str, str]]] = []
        for idx, item in enumerate(payload.items, start=1):
            src = Path(item.source_path.strip().strip('"'))
            if not src.exists():
                raise HTTPException(status_code=400, detail=f"第 {idx} 项源文件不存在：{src}")
            if not item.chapters:
                raise HTTPException(status_code=400, detail=f"第 {idx} 项（{src.name}）没有有效章节。")
            out_dir = (
                Path(item.output_dir.strip())
                if item.output_dir.strip()
                else resolve_default_split_dir(src, s.default_library_dir)
            )
            chs = [Chapter(c.index, c.start_ms, c.end_ms, c.title) for c in item.chapters]
            validated.append((src, out_dir, chs, item.media_tags))

        task_ids: list[str] = []
        for src, out_dir, chs, m_tags in validated:
            if mode == "split":
                def _make_split_fn(
                    _src: Path = src,
                    _out_dir: Path = out_dir,
                    _chs: list[Chapter] = chs,
                    _tags: dict[str, str] = m_tags,
                ):
                    def _work(task_rec: TaskRecord) -> dict[str, Any]:
                        task_rec.add_log(f"开始无损拆分 {_src.name} → {_out_dir}", "info")
                        files, manifest = split_media_by_chapters(
                            media_path=_src,
                            chapters=_chs,
                            out_dir=_out_dir,
                            ffmpeg_exe=ffmpeg,
                            media_tags=_tags,
                            log_cb=task_rec.add_log,
                            progress_cb=lambda cur, tot: task_rec.set_progress(
                                cur, tot, detail=f"已拆分 {cur}/{tot} 轨"
                            ),
                            stop_event=task_rec.stop_event,
                        )
                        task_rec.add_log(f"✔ 无损拆分完成：共 {len(files)} 轨（清单 {manifest.name}）", "ok")
                        return {"outputs": files, "output_dir": _out_dir}

                    return _work

                rec = task_manager.start("split", f"无损分轨：{src.name}", _make_split_fn())
                task_ids.append(rec.task_id)
            else:
                sub_payload = PipelineStartPayload(
                    source_path=str(src),
                    output_dir=str(out_dir),
                    chapters=[
                        ChapterItemPayload(index=c.index, start_ms=c.start_ms, end_ms=c.end_ms, title=c.title)
                        for c in chs
                    ],
                    media_tags=m_tags,
                    transcribe_backend=payload.transcribe_backend,
                    transcribe_model_preset=payload.transcribe_model_preset,
                    transcribe_custom_model=payload.transcribe_custom_model,
                    transcribe_mode=payload.transcribe_mode,
                    translate_engine=payload.translate_engine,
                    translate_base_url=payload.translate_base_url,
                    translate_model=payload.translate_model,
                    new_api_key=payload.new_api_key,
                    custom_system_prompt=payload.custom_system_prompt,
                    glossary=payload.glossary,
                    enable_thinking=payload.enable_thinking,
                    full_track_context=payload.full_track_context,
                    batch_size=payload.batch_size,
                    context_size=payload.context_size,
                    output_style=payload.output_style,
                    formats=payload.formats,
                    llama_auto_stop=payload.llama_auto_stop,
                )
                res = start_pipeline_api(sub_payload)
                task_ids.append(res["task_id"])

        return {"task_ids": task_ids, "count": len(task_ids)}

    # ------------------------------------------------------------------
    # Tasks & SSE Streaming
    # ------------------------------------------------------------------
    @app.get("/api/tasks")
    def list_tasks_api():
        return {"tasks": task_manager.list_recent()}

    @app.post("/api/tasks/cancel-queued")
    def cancel_queued_tasks_api():
        return {"cancelled_count": task_manager.cancel_queued()}

    @app.get("/api/tasks/{task_id}")
    def get_task_api(task_id: str):
        rec = task_manager.get(task_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Task not found")
        return rec.snapshot(queue_position=task_manager.queue_position(task_id))

    @app.post("/api/tasks/{task_id}/cancel")
    def cancel_task_api(task_id: str):
        ok = task_manager.cancel(task_id)
        return {"cancelled": ok}

    @app.get("/api/tasks/{task_id}/events")
    async def task_events_sse(task_id: str):
        rec = task_manager.get(task_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Task not found")

        q = rec.subscribe()

        async def _gen():
            try:
                snap = rec.snapshot(queue_position=task_manager.queue_position(task_id))
                yield f"event: snapshot\ndata: {json.dumps(snap, ensure_ascii=False)}\n\n"
                if snap["status"] not in ("queued", "running"):
                    return
                while True:
                    try:
                        item = await asyncio.to_thread(q.get, True, 15.0)
                        yield f"event: {item['event']}\ndata: {json.dumps(item['data'], ensure_ascii=False)}\n\n"
                        if item["event"] == "done":
                            return
                    except queue.Empty:
                        yield ": keepalive\n\n"
                        if rec.status not in ("queued", "running"):
                            yield f"event: done\ndata: {json.dumps(rec.snapshot(), ensure_ascii=False)}\n\n"
                            return
            finally:
                rec.unsubscribe(q)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    return app
