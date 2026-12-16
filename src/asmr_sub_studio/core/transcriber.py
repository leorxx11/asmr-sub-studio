"""Pluggable cross-platform transcription backends.

Supported today:
- `chickenrice_cli`: Windows Faster-Whisper-TransWithAI-ChickenRice (`infer.exe`, CUDA 11.8/12.2/12.8 & AMD ROCm + ASMR VAD)
- `faster_whisper`: Pure-Python `faster-whisper` (Windows/Linux CUDA or CPU; macOS CPU via Accelerate)
- `mlx_whisper`: macOS Apple Silicon (Metal) placeholder interface ready for future implementation
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from asmr_sub_studio.core.chapters import AUDIO_EXTS, VIDEO_EXTS
from asmr_sub_studio.core.translator import SubEntry, kill_process_tree, write_subtitle_outputs

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
DEFAULT_AUDIO_SUFFIXES = "mp3,wav,flac,m4a,aac,ogg,wma,mp4,mkv,avi,mov,webm,flv,wmv"
WRITING_SUB_RE = re.compile(r"正在写入[：:]\s*(.+\.(?:srt|vtt|lrc|txt))", re.IGNORECASE)
TQDM_PCT_RE = re.compile(r"(?:^|\s)(\d{1,3})%\|")
VAD_PROGRESS_RE = re.compile(
    r"VAD进度[：:]\s*(\d+)\s*/\s*(\d+)\s*块\s*[\(（]\s*(\d+(?:\.\d+)?)%\s*[\)）]"
)
SMART_VAD_PLAN_RE = re.compile(r"Smart VAD split planned\s+(\d+)\s+chunk", re.IGNORECASE)
PROCESSING_TRACK_RE = re.compile(r"正在处理[\(（][^，,]+[，,]\s*(\d+)\s*/\s*(\d+)[\)）][：:]\s*(.+)")
DURATION_SEC_RE = re.compile(r"^时长[：:]\s*(\d+(?:\.\d+)?)\s*秒")
MODEL_INFO_RE = re.compile(r"模型运行精度[：:]\s*(.+)")

_NOISY_PREFIXES = (
    "Runtime hook:",
    "日志文件：",
    "程序版本：",
    "Python版本：",
    "运行平台：",
    "运行参数：",
    "生成配置：",
    "自动选择计算类型",
    "输出目录：",
    "正在初始化增强VAD模型",
    "已从 ",
    "Segment merge:",
    "Smart VAD split:",
    "找到 ",
    "处理任务（",
    "处理任务(",
    "====",
    "⚠",
    "本软件开源于",
    "开发团队:",
    "任何第三方非免费下载",
    "VAD注入已停用",
)


def _format_sec_hms(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _is_noisy_cli_line(text: str) -> bool:
    if text.startswith("Runtime hook:"):
        return True
    low = text.lower()
    if any(k in low for k in ("error", "traceback", "warning", "exception", "失败", "异常", "out of memory")):
        return False
    return any(text.startswith(prefix) for prefix in _NOISY_PREFIXES)


class _ChickenRiceProgressTracker:
    """Parse ChickenRice CLI stdout into smooth 0..100% progress and clean studio logs."""

    def __init__(self, total_files: int) -> None:
        self.total_files = max(1, total_files)
        self.completed_stems: set[str] = set()
        self.current_track_no: int = 1
        self.current_track_name: str = ""
        self.current_duration_s: float | None = None
        self.planned_chunks: int = 0
        self.chunks_done: int = 0
        self.last_logged_chunk_pct: int = 0
        self.file_frac: float = 0.0
        self.last_overall: float = 0.0

    def _track_no(self) -> int:
        return min(self.total_files, max(self.current_track_no, len(self.completed_stems) + 1))

    def _overall(self) -> float:
        done = min(self.total_files, len(self.completed_stems))
        if done >= self.total_files:
            raw = 100.0
        else:
            raw = ((done + min(0.98, max(0.0, self.file_frac))) / self.total_files) * 100.0
        self.last_overall = max(self.last_overall, min(99.5, raw))
        return self.last_overall

    def feed(self, text: str) -> tuple[float | None, str | None, str | None, str] | None:
        """Process one stdout line.

        Returns `(percent_or_None, detail_or_None, log_text_or_None, log_level)` when handled,
        or `None` to fall through to default logging.
        If `log_text_or_None == ""`, the line is silently consumed without printing to the log box.
        """
        if not text:
            return None, None, "", "log"

        # 1. Writing finished subtitle file
        m_write = WRITING_SUB_RE.search(text)
        if m_write:
            p = Path(m_write.group(1).strip())
            is_new = p.stem.lower() not in self.completed_stems
            self.completed_stems.add(p.stem.lower())
            tno = min(self.total_files, len(self.completed_stems))
            dur_txt = f"（音频 {_format_sec_hms(self.current_duration_s)}）" if self.current_duration_s else ""
            if is_new:
                self.planned_chunks = 0
                self.chunks_done = 0
                self.last_logged_chunk_pct = 0
                self.file_frac = 0.0
                self.current_duration_s = None
            pct = max(self.last_overall, (tno / self.total_files) * 100.0)
            self.last_overall = min(99.5, pct)
            return (
                self.last_overall,
                f"已完成 {tno}/{self.total_files} 轨",
                f"  ✓ [{tno}/{self.total_files}] 转录完成：{p.name}{dur_txt}",
                "ok",
            )

        # 2. Starting a specific track (`正在处理（transcribe，3/10）：C:\...\03.m4a`)
        m_proc = PROCESSING_TRACK_RE.search(text)
        if m_proc:
            cur_idx = max(1, int(m_proc.group(1)))
            tot_idx = max(1, int(m_proc.group(2)))
            self.total_files = max(self.total_files, tot_idx)
            self.current_track_no = cur_idx
            self.current_track_name = Path(m_proc.group(3).strip()).name
            self.current_duration_s = None
            self.planned_chunks = 0
            self.chunks_done = 0
            self.last_logged_chunk_pct = 0
            self.file_frac = 0.0
            return (
                self._overall(),
                f"转录 [{cur_idx}/{self.total_files}] · VAD 扫描中",
                f"▶ [{cur_idx}/{self.total_files}] 开始转录：{self.current_track_name}",
                "info",
            )

        # 3. Model loading milestones
        if "正在加载Whisper模型" in text:
            return self.last_overall, "正在加载 Whisper 模型...", "⏳ 正在加载 Whisper 模型...", "info"
        m_model = MODEL_INFO_RE.search(text)
        if m_model:
            return self.last_overall, f"准备转录（共 {self.total_files} 轨）", f"✓ Whisper 模型就绪（{m_model.group(1).strip()}）", "ok"
        if "增强VAD已激活" in text:
            return None, None, f"✓ {text.lstrip('✓✔ ').strip()}", "info"

        # 4. Track duration line (stored silently, shown cleanly on track completion)
        m_dur = DURATION_SEC_RE.match(text)
        if m_dur:
            self.current_duration_s = float(m_dur.group(1))
            return None, None, "", "log"

        # 5. Smart VAD chunk plan (checked BEFORE VAD_PROGRESS_RE because they often arrive glued on one CR line)
        m_plan = SMART_VAD_PLAN_RE.search(text)
        if m_plan:
            self.planned_chunks = max(1, int(m_plan.group(1)))
            self.chunks_done = 0
            self.last_logged_chunk_pct = 0
            self.file_frac = max(self.file_frac, 0.20)
            tno = self._track_no()
            return (
                self._overall(),
                f"转录 [{tno}/{self.total_files}] · 分块 0/{self.planned_chunks}",
                f"  ├ Smart VAD 切分为 {self.planned_chunks} 个语音块，逐块识别中...",
                "log",
            )

        # 6. VAD progress lines (supports both ASCII () and full-width （）)
        m_vad = VAD_PROGRESS_RE.search(text)
        if m_vad:
            cur = int(m_vad.group(1))
            tot = max(1, int(m_vad.group(2)))
            tno = self._track_no()
            if self.planned_chunks > 0:
                if cur >= tot:
                    self.chunks_done = min(self.planned_chunks, self.chunks_done + 1)
                self.file_frac = max(
                    self.file_frac, 0.20 + (self.chunks_done / self.planned_chunks) * 0.76
                )
                chunk_pct = int(round((self.chunks_done / self.planned_chunks) * 100))
                # Log clean milestones (~every 25% or final chunk) instead of spamming every single chunk
                should_log = (
                    cur >= tot
                    and self.chunks_done > 0
                    and (
                        self.chunks_done == self.planned_chunks
                        or chunk_pct >= self.last_logged_chunk_pct + 25
                    )
                )
                log_msg = ""
                if should_log:
                    self.last_logged_chunk_pct = chunk_pct
                    log_msg = f"  ├ 识别进度：{self.chunks_done}/{self.planned_chunks} 块 ({chunk_pct}%)"
                return (
                    self._overall(),
                    f"转录 [{tno}/{self.total_files}] · 分块 {self.chunks_done}/{self.planned_chunks}",
                    log_msg,
                    "log",
                )
            if tot > 1:
                self.file_frac = max(self.file_frac, (cur / tot) * 0.20)
                vad_pct = int(round((cur / tot) * 100))
                return (
                    self._overall(),
                    f"转录 [{tno}/{self.total_files}] · VAD 扫描 {vad_pct}%",
                    "",
                    "log",
                )
            self.file_frac = max(self.file_frac, 0.35)
            return (
                self._overall(),
                f"转录 [{tno}/{self.total_files}] · 语音识别中",
                "",
                "log",
            )

        # 7. Fallback tqdm percentage
        m_tqdm = TQDM_PCT_RE.search(text)
        if m_tqdm:
            file_pct = min(100, max(0, int(m_tqdm.group(1))))
            self.file_frac = max(self.file_frac, file_pct / 100.0)
            tno = self._track_no()
            return (
                self._overall(),
                f"转录 [{tno}/{self.total_files}] · {file_pct}%",
                "",
                "log",
            )

        # 8. Filter noisy startup/config boilerplate
        if _is_noisy_cli_line(text):
            return None, None, "", "log"

        return None


def collect_media_files(inputs: list[Path]) -> list[Path]:
    exts = AUDIO_EXTS | VIDEO_EXTS
    out: list[Path] = []
    seen: set[str] = set()
    for p in inputs:
        if p.is_file() and p.suffix.lower() in exts:
            k = str(p.resolve())
            if k not in seen:
                seen.add(k)
                out.append(p)
        elif p.is_dir():
            for fp in sorted(p.rglob("*")):
                if fp.is_file() and fp.suffix.lower() in exts:
                    k = str(fp.resolve())
                    if k not in seen:
                        seen.add(k)
                        out.append(fp)
    return out


def _decode_bytes(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("gbk", errors="replace")


@dataclass
class TranscribeRequest:
    inputs: list[Path]
    backend: str = "chickenrice_cli"  # chickenrice_cli | faster_whisper | mlx_whisper
    model_path: str = ""  # Empty = backend default (e.g. ChickenRice models/)
    task: str = "transcribe"  # transcribe | translate
    mode: str = "gpu_standard"  # gpu_standard | gpu_batch | gpu_low_vram | cpu
    sub_formats: list[str] = field(default_factory=lambda: ["srt"])
    output_dir: str = ""
    overwrite: bool = False
    max_batch_size: int = 8
    infer_exe: str = ""


class TranscriberBackend(ABC):
    """Abstract interface for audio/video transcription backends."""

    @abstractmethod
    def run(
        self,
        req: TranscribeRequest,
        log_cb: Callable[[str, str], None],
        stop_event: threading.Event,
        progress_cb: Callable[[float, str], None] | None = None,
        file_done_cb: Callable[[Path], None] | None = None,
    ) -> list[Path]:
        """Run transcription and return generated subtitle file paths."""


DEFAULT_MLX_MODEL_REPO = "mlx-community/whisper-large-v3-turbo"
MLX_MODEL_PRESETS: dict[str, str] = {
    "whisper_ja": "mlx-community/whisper-large-v3-turbo",
    "mlx_large_v3": "mlx-community/whisper-large-v3-mlx",
    "mlx_kotoba": "enet45/kotoba-whisper-v2.1-mlx-fp16",
}


def resolve_transcribe_model_path(
    backend: str,
    model_preset: str,
    custom_model_path: str = "",
    whisper_ja_model_dir: str = "",
) -> str:
    """Resolve model path or HuggingFace repo ID cleanly across Windows & macOS backends."""
    if model_preset == "custom":
        return custom_model_path.strip()
    if backend == "mlx_whisper":
        return MLX_MODEL_PRESETS.get(model_preset, DEFAULT_MLX_MODEL_REPO)
    if model_preset == "whisper_ja":
        return whisper_ja_model_dir.strip()
    return ""


class ChickenRiceCliBackend(TranscriberBackend):
    """Calls external Faster-Whisper-TransWithAI-ChickenRice `infer.exe`."""

    def run(
        self,
        req: TranscribeRequest,
        log_cb: Callable[[str, str], None],
        stop_event: threading.Event,
        progress_cb: Callable[[float, str], None] | None = None,
        file_done_cb: Callable[[Path], None] | None = None,
    ) -> list[Path]:
        if sys.platform != "win32":
            raise RuntimeError(
                "ChickenRice CLI (infer.exe) 为 Windows 专用后端，无法在当前系统运行。"
                "在 macOS 上请切换为 `mlx_whisper`（Apple Silicon Metal GPU）或 `faster_whisper` 后端。"
            )
        infer_exe = Path(req.infer_exe)
        if not req.infer_exe or not infer_exe.exists():
            raise FileNotFoundError(
                f"未找到 ChickenRice infer.exe：{req.infer_exe or '(未配置)'}。"
                "请在「环境设置」中指定 infer.exe 路径，或切换为 faster_whisper 后端。"
            )

        cmd = [
            str(infer_exe),
            f"--audio_suffixes={DEFAULT_AUDIO_SUFFIXES}",
            f"--sub_formats={','.join(req.sub_formats)}",
            f"--task={req.task}",
            "--log_level=INFO",
        ]
        if req.mode == "gpu_standard":
            cmd.append("--device=cuda")
        elif req.mode == "gpu_batch":
            cmd.extend(["--device=cuda", "--enable_batching", f"--max_batch_size={max(1, req.max_batch_size)}"])
        elif req.mode == "gpu_low_vram":
            cmd.extend(["--device=cuda", "--compute_type=int8_float16"])
        else:
            cmd.append("--device=cpu")

        if req.overwrite:
            cmd.append("--overwrite")
        if req.output_dir:
            cmd.append(f"--output_dir={req.output_dir}")
        if req.model_path:
            cmd.append(f"--model_name_or_path={req.model_path}")
        cmd.extend(str(p) for p in req.inputs)

        log_cb(f"启动 ChickenRice CLI：{infer_exe.name}（任务={req.task}，模式={req.mode}）", "info")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            cmd,
            cwd=str(infer_exe.parent),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=CREATE_NO_WINDOW,
        )

        # Monitor stop_event to cleanly kill process tree
        stop_done = threading.Event()

        def _watch_stop():
            while not stop_done.is_set():
                if stop_event.is_set():
                    kill_process_tree(proc.pid)
                    return
                stop_done.wait(0.25)

        threading.Thread(target=_watch_stop, daemon=True).start()

        generated: list[Path] = []
        tracker = _ChickenRiceProgressTracker(len(collect_media_files(req.inputs)))
        last_reported_pct = -1.0
        last_reported_detail = ""

        def _report(pct: float, detail: str) -> None:
            nonlocal last_reported_pct, last_reported_detail
            if not progress_cb:
                return
            clamped = min(99.5, max(0.0, pct))
            if detail != last_reported_detail or abs(clamped - last_reported_pct) >= 0.1 or clamped == 0.0:
                last_reported_pct = clamped
                last_reported_detail = detail
                progress_cb(clamped, detail)

        _report(0.0, f"准备转录（共 {tracker.total_files} 轨）")

        buf = b""
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        try:
            while True:
                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                buf += chunk
                while True:
                    idx_n = buf.find(b"\n")
                    idx_r = buf.find(b"\r")
                    if idx_n == -1 and idx_r == -1:
                        break
                    cut = idx_n if (idx_r == -1 or (idx_n != -1 and idx_n < idx_r)) else idx_r
                    line_bytes = buf[:cut]
                    skip = 2 if (cut == idx_r and buf[cut : cut + 2] == b"\r\n") else 1
                    buf = buf[cut + skip :]
                    text = _decode_bytes(line_bytes).strip()
                    if not text:
                        continue
                    m = WRITING_SUB_RE.search(text)
                    if m:
                        p = Path(m.group(1).strip())
                        if not p.is_absolute():
                            p = (infer_exe.parent / p).resolve()
                        if p not in generated:
                            generated.append(p)
                            if file_done_cb and p.suffix.lower() == ".srt":
                                file_done_cb(p)
                    prog = tracker.feed(text)
                    if prog is not None:
                        pct, detail, log_override, log_lvl = prog
                        if pct is not None and detail is not None:
                            _report(pct, detail)
                        if log_override == "":
                            continue
                        if log_override is not None:
                            log_cb(log_override, log_lvl)
                            continue
                    low = text.lower()
                    lvl = "err" if ("error" in low or "traceback" in low) else ("warn" if "warning" in low else "log")
                    log_cb(text, lvl)
            if buf.strip():
                log_cb(_decode_bytes(buf).strip(), "log")
            rc = proc.wait()
        finally:
            stop_done.set()

        if stop_event.is_set():
            raise InterruptedError("已手动停止转录")
        if rc != 0:
            raise RuntimeError(f"infer.exe 异常退出（退出码 {rc}）")
        return generated


class FasterWhisperBackend(TranscriberBackend):
    """Cross-platform pure-Python faster-whisper backend (`uv sync --extra faster-whisper`)."""

    def run(
        self,
        req: TranscribeRequest,
        log_cb: Callable[[str, str], None],
        stop_event: threading.Event,
        progress_cb: Callable[[float, str], None] | None = None,
        file_done_cb: Callable[[Path], None] | None = None,
    ) -> list[Path]:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "尚未安装 faster-whisper 依赖，请运行 `uv sync --extra faster-whisper` 后重试。"
            ) from exc

        media_files = collect_media_files(req.inputs)
        if not media_files:
            raise ValueError("未找到可处理的音视频文件。")

        model_id = req.model_path or "TransWithAI/whisper-ja-1.5B-ct2"
        if req.mode == "cpu" or sys.platform == "darwin":
            device = "cpu"
            compute_type = "int8"
            if sys.platform == "darwin" and req.mode != "cpu":
                log_cb("提示：CTranslate2 在 macOS 上不支持 Metal GPU，自动使用 CPU (int8 + Accelerate)；如需 GPU 加速可切换 mlx-whisper。", "warn")
        elif req.mode == "gpu_low_vram":
            device, compute_type = "cuda", "int8_float16"
        else:
            device, compute_type = "cuda", "auto"

        log_cb(f"⏳ 正在加载 faster-whisper 模型：{model_id}（{device} · {compute_type}）...", "info")
        if progress_cb:
            progress_cb(0.0, "正在加载 faster-whisper 模型...")
        model = WhisperModel(model_id, device=device, compute_type=compute_type)
        log_cb(f"✓ 模型就绪（{device} · {compute_type}）", "ok")

        generated: list[Path] = []
        want_vtt = "vtt" in req.sub_formats
        want_srt = "srt" in req.sub_formats
        want_lrc = "lrc" in req.sub_formats
        want_txt = "txt" in req.sub_formats

        for idx, fp in enumerate(media_files, start=1):
            if stop_event.is_set():
                raise InterruptedError("已手动停止转录")
            out_dir = Path(req.output_dir) if req.output_dir else fp.parent
            out_base = out_dir / fp.stem
            if not req.overwrite and (
                (want_srt and Path(f"{out_base}.srt").exists())
                or (want_vtt and Path(f"{out_base}.vtt").exists())
            ):
                log_cb(f"  ├ [{idx}/{len(media_files)}] 跳过已存在字幕：{fp.name}", "warn")
                if progress_cb:
                    progress_cb((idx / len(media_files)) * 100.0, f"已完成 {idx}/{len(media_files)} 轨")
                continue

            t0 = time.time()
            log_cb(f"▶ [{idx}/{len(media_files)}] 开始转录：{fp.name}", "info")
            segments, info = model.transcribe(
                str(fp),
                language="ja",
                task=req.task,
                vad_filter=True,
                repetition_penalty=1.1,
            )
            dur = float(getattr(info, "duration", 0.0) or 0.0)
            entries: list[SubEntry] = []
            last_pct_mark = -1
            for seg in segments:
                if stop_event.is_set():
                    raise InterruptedError("已手动停止转录")
                txt = seg.text.strip()
                if txt:
                    entries.append(
                        SubEntry(len(entries) + 1, int(seg.start * 1000), int(seg.end * 1000), txt)
                    )
                if progress_cb and dur > 0:
                    file_frac = min(1.0, max(0.0, float(seg.end) / dur))
                    pct_int = int(file_frac * 100)
                    if pct_int >= last_pct_mark + 2:
                        last_pct_mark = pct_int
                        overall = ((idx - 1 + file_frac) / len(media_files)) * 100.0
                        progress_cb(overall, f"转录 [{idx}/{len(media_files)}] · {pct_int}%")
            written = write_subtitle_outputs(
                entries=entries,
                translations=[e.text for e in entries],
                out_base=out_base,
                write_vtt=want_vtt,
                write_srt=want_srt,
                write_lrc=want_lrc,
                write_txt=want_txt,
            )
            generated.extend(written)
            if file_done_cb:
                for wf in written:
                    if wf.suffix.lower() == ".srt":
                        file_done_cb(wf)
            if progress_cb:
                progress_cb((idx / len(media_files)) * 100.0, f"已完成 {idx}/{len(media_files)} 轨")
            elapsed = max(0.1, time.time() - t0)
            log_cb(
                f"  ✓ [{idx}/{len(media_files)}] 转录完成：{', '.join(w.name for w in written)}（{len(entries)} 句，耗时 {elapsed:.1f}s）",
                "ok",
            )

        return generated


class MlxWhisperBackend(TranscriberBackend):
    """macOS Apple Silicon (MLX / Metal GPU) native transcription backend (`uv sync --extra mac`)."""

    @staticmethod
    def _resolve_model_repo(raw_model: str, log_cb: Callable[[str, str], None]) -> str:
        cand = (raw_model or "").strip()
        if not cand:
            return DEFAULT_MLX_MODEL_REPO
        # Guard against accidentally passing a CTranslate2 model folder (`model.bin` without MLX weights)
        p = Path(cand)
        if p.exists() and p.is_dir():
            has_ct2 = (p / "model.bin").exists()
            has_mlx = any((p / fn).exists() for fn in ("weights.npz", "weights.safetensors", "model.safetensors"))
            if has_ct2 and not has_mlx:
                log_cb(
                    f"检测到本地目录为 CTranslate2 格式而非 MLX 权重，自动切换为官方 MLX 模型：{DEFAULT_MLX_MODEL_REPO}",
                    "warn",
                )
                return DEFAULT_MLX_MODEL_REPO
        return cand

    def run(
        self,
        req: TranscribeRequest,
        log_cb: Callable[[str, str], None],
        stop_event: threading.Event,
        progress_cb: Callable[[float, str], None] | None = None,
        file_done_cb: Callable[[Path], None] | None = None,
    ) -> list[Path]:
        if sys.platform != "darwin":
            raise RuntimeError(
                "`mlx-whisper` 为 macOS Apple Silicon (Metal GPU) 专用后端。"
                "当前平台请使用 `chickenrice_cli`（Windows）或 `faster_whisper`。"
            )
        try:
            import mlx_whisper
        except ImportError as exc:
            raise RuntimeError(
                "尚未安装 mlx-whisper 依赖，请在 macOS Apple Silicon 上运行 `uv sync --extra mac` 后重试。"
            ) from exc

        media_files = collect_media_files(req.inputs)
        if not media_files:
            raise ValueError("未找到可处理的音视频文件。")

        model_repo = self._resolve_model_repo(req.model_path, log_cb)
        log_cb(f"⏳ 启动 MLX Whisper（Apple Silicon Metal GPU · 模型：{model_repo}）...", "info")
        if progress_cb:
            progress_cb(0.0, f"加载 MLX 模型（共 {len(media_files)} 轨）")

        generated: list[Path] = []
        want_vtt = "vtt" in req.sub_formats
        want_srt = "srt" in req.sub_formats
        want_lrc = "lrc" in req.sub_formats
        want_txt = "txt" in req.sub_formats

        for idx, fp in enumerate(media_files, start=1):
            if stop_event.is_set():
                raise InterruptedError("已手动停止转录")
            out_dir = Path(req.output_dir) if req.output_dir else fp.parent
            out_base = out_dir / fp.stem
            if not req.overwrite and (
                (want_srt and Path(f"{out_base}.srt").exists())
                or (want_vtt and Path(f"{out_base}.vtt").exists())
            ):
                log_cb(f"  ├ [{idx}/{len(media_files)}] 跳过已存在字幕：{fp.name}", "warn")
                if progress_cb:
                    progress_cb((idx / len(media_files)) * 100.0, f"已完成 {idx}/{len(media_files)} 轨")
                continue

            t0 = time.time()
            log_cb(f"▶ [{idx}/{len(media_files)}] 开始转录：{fp.name}", "info")
            if progress_cb:
                base_pct = ((idx - 1) / len(media_files)) * 100.0
                progress_cb(base_pct, f"MLX 转录 [{idx}/{len(media_files)}] · {fp.name}")

            result = mlx_whisper.transcribe(
                str(fp),
                path_or_hf_repo=model_repo,
                language="ja",
                task=req.task,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
                compression_ratio_threshold=2.4,
                verbose=False,
            )

            if stop_event.is_set():
                raise InterruptedError("已手动停止转录")

            entries: list[SubEntry] = []
            for seg in result.get("segments") or []:
                txt = str(seg.get("text") or "").strip()
                if not txt:
                    continue
                start_ms = max(0, int(round(float(seg.get("start", 0.0)) * 1000)))
                end_ms = max(start_ms + 100, int(round(float(seg.get("end", 0.0)) * 1000)))
                entries.append(SubEntry(len(entries) + 1, start_ms, end_ms, txt))

            written = write_subtitle_outputs(
                entries=entries,
                translations=[e.text for e in entries],
                out_base=out_base,
                write_vtt=want_vtt,
                write_srt=want_srt,
                write_lrc=want_lrc,
                write_txt=want_txt,
            )
            generated.extend(written)
            if file_done_cb:
                for wf in written:
                    if wf.suffix.lower() == ".srt":
                        file_done_cb(wf)
            elapsed = max(0.1, time.time() - t0)
            if progress_cb:
                progress_cb((idx / len(media_files)) * 100.0, f"已完成 {idx}/{len(media_files)} 轨")
            log_cb(
                f"  ✓ [{idx}/{len(media_files)}] 转录完成：{', '.join(w.name for w in written)}（{len(entries)} 句，耗时 {elapsed:.1f}s）",
                "ok",
            )

        return generated


def get_transcriber_backend(name: str) -> TranscriberBackend:
    backends: dict[str, type[TranscriberBackend]] = {
        "chickenrice_cli": ChickenRiceCliBackend,
        "faster_whisper": FasterWhisperBackend,
        "mlx_whisper": MlxWhisperBackend,
    }
    cls = backends.get(name)
    if cls is None:
        raise ValueError(f"Unknown transcriber backend: {name}")
    return cls()
