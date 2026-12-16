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
VAD_PROGRESS_RE = re.compile(r"VAD进度[：:]\s*(\d+)\s*/\s*(\d+)\s*块\s*\((\d+(?:\.\d+)?)%\)")
SMART_VAD_PLAN_RE = re.compile(r"Smart VAD split planned\s+(\d+)\s+chunk", re.IGNORECASE)


class _ChickenRiceProgressTracker:
    """Parse ChickenRice CLI stdout into smooth 0..100% progress across files and Smart VAD chunks."""

    def __init__(self, total_files: int) -> None:
        self.total_files = max(1, total_files)
        self.completed_stems: set[str] = set()
        self.planned_chunks: int = 0
        self.chunks_done: int = 0
        self.file_frac: float = 0.0
        self.last_overall: float = 0.0

    def _current_track_no(self) -> int:
        return min(self.total_files, len(self.completed_stems) + 1)

    def _overall(self) -> float:
        done = min(self.total_files, len(self.completed_stems))
        if done >= self.total_files:
            raw = 100.0
        else:
            raw = ((done + min(0.98, max(0.0, self.file_frac))) / self.total_files) * 100.0
        self.last_overall = max(self.last_overall, min(99.5, raw))
        return self.last_overall

    def feed(self, text: str) -> tuple[float, str, str | None] | None:
        """Process one stdout line.

        Returns `(percent, detail, replacement_log_or_None)` if progress changed, else `None`.
        `replacement_log_or_None` is `""` to suppress noisy progress-only lines, or a clean log string.
        """
        m_write = WRITING_SUB_RE.search(text)
        if m_write:
            p = Path(m_write.group(1).strip())
            self.completed_stems.add(p.stem.lower())
            self.planned_chunks = 0
            self.chunks_done = 0
            self.file_frac = 0.0
            done = min(self.total_files, len(self.completed_stems))
            pct = max(self.last_overall, (done / self.total_files) * 100.0)
            self.last_overall = min(99.5, pct)
            return self.last_overall, f"已完成 {done}/{self.total_files} 轨", None

        # Check Smart VAD plan BEFORE VAD progress (they often appear glued on the same CR line)
        m_plan = SMART_VAD_PLAN_RE.search(text)
        if m_plan:
            self.planned_chunks = max(1, int(m_plan.group(1)))
            self.chunks_done = 0
            self.file_frac = max(self.file_frac, 0.20)
            tno = self._current_track_no()
            return (
                self._overall(),
                f"转录第 {tno}/{self.total_files} 轨 · 分块 0/{self.planned_chunks}",
                f"第 {tno}/{self.total_files} 轨 Smart VAD 切分为 {self.planned_chunks} 块，开始逐块识别...",
            )

        m_vad = VAD_PROGRESS_RE.search(text)
        if m_vad:
            cur = int(m_vad.group(1))
            tot = max(1, int(m_vad.group(2)))
            tno = self._current_track_no()
            if self.planned_chunks > 0:
                if cur >= tot:
                    self.chunks_done = min(self.planned_chunks, self.chunks_done + 1)
                self.file_frac = max(
                    self.file_frac, 0.20 + (self.chunks_done / self.planned_chunks) * 0.76
                )
                return (
                    self._overall(),
                    f"转录第 {tno}/{self.total_files} 轨 · 分块 {self.chunks_done}/{self.planned_chunks}",
                    f"第 {tno}/{self.total_files} 轨识别中：{self.chunks_done}/{self.planned_chunks} 块"
                    if cur >= tot
                    else "",
                )
            if tot > 1:
                self.file_frac = max(self.file_frac, (cur / tot) * 0.20)
                vad_pct = int(round((cur / tot) * 100))
                return (
                    self._overall(),
                    f"转录第 {tno}/{self.total_files} 轨 · VAD {vad_pct}%",
                    "" if cur < tot else None,
                )
            self.file_frac = max(self.file_frac, 0.35)
            return (
                self._overall(),
                f"转录第 {tno}/{self.total_files} 轨 · 语音识别中",
                None,
            )

        m_tqdm = TQDM_PCT_RE.search(text)
        if m_tqdm:
            file_pct = min(100, max(0, int(m_tqdm.group(1))))
            self.file_frac = max(self.file_frac, file_pct / 100.0)
            tno = self._current_track_no()
            return (
                self._overall(),
                f"转录第 {tno}/{self.total_files} 轨 · {file_pct}%",
                "",
            )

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
    ) -> list[Path]:
        """Run transcription and return generated subtitle file paths."""


class ChickenRiceCliBackend(TranscriberBackend):
    """Calls external Faster-Whisper-TransWithAI-ChickenRice `infer.exe`."""

    def run(
        self,
        req: TranscribeRequest,
        log_cb: Callable[[str, str], None],
        stop_event: threading.Event,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> list[Path]:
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

        def _report(pct: float, detail: str) -> None:
            nonlocal last_reported_pct
            if not progress_cb:
                return
            clamped = min(99.5, max(0.0, pct))
            if abs(clamped - last_reported_pct) >= 0.4 or clamped == 0.0:
                last_reported_pct = clamped
                progress_cb(clamped, detail)

        _report(0.0, f"准备转录（共 {tracker.total_files} 个音频）")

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
                        if p not in generated:
                            generated.append(p)
                    prog = tracker.feed(text)
                    if prog is not None:
                        pct, detail, log_override = prog
                        _report(pct, detail)
                        if log_override == "":
                            continue
                        if log_override is not None:
                            log_cb(log_override, "info")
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

    def _collect_media_files(self, inputs: list[Path]) -> list[Path]:
        exts = AUDIO_EXTS | VIDEO_EXTS
        out: list[Path] = []
        for p in inputs:
            if p.is_file() and p.suffix.lower() in exts:
                out.append(p)
            elif p.is_dir():
                for fp in sorted(p.rglob("*")):
                    if fp.is_file() and fp.suffix.lower() in exts:
                        out.append(fp)
        return out

    def run(
        self,
        req: TranscribeRequest,
        log_cb: Callable[[str, str], None],
        stop_event: threading.Event,
        progress_cb: Callable[[float, str], None] | None = None,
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
                log_cb("提示：CTranslate2 在 macOS 上不支持 Metal GPU，自动切换为 CPU (int8 + Accelerate)。", "warn")
        elif req.mode == "gpu_low_vram":
            device, compute_type = "cuda", "int8_float16"
        else:
            device, compute_type = "cuda", "auto"

        log_cb(f"正在加载 faster-whisper 模型：{model_id}（device={device}, compute_type={compute_type}）...", "info")
        model = WhisperModel(model_id, device=device, compute_type=compute_type)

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
                log_cb(f"[{idx}/{len(media_files)}] 跳过已存在字幕：{fp.name}", "warn")
                continue

            log_cb(f"[{idx}/{len(media_files)}] 正在转录：{fp.name}", "info")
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
                        progress_cb(overall, f"转录第 {idx}/{len(media_files)} 轨 · {pct_int}%")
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
            if progress_cb:
                progress_cb((idx / len(media_files)) * 100.0, f"已完成 {idx}/{len(media_files)} 轨")
            log_cb(f"  -> 已写出 {len(entries)} 条字幕：{', '.join(w.name for w in written)}", "ok")

        return generated


class MlxWhisperBackend(TranscriberBackend):
    """macOS Apple Silicon (MLX / Metal GPU) placeholder backend.

    Architecture hook for future macOS native Metal acceleration using `mlx-whisper`
    + `efwkjn/whisper-ja-1.5B` (MLX weights) + ONNX ASMR VAD (`onnxruntime`).
    """

    def run(
        self,
        req: TranscribeRequest,
        log_cb: Callable[[str, str], None],
        stop_event: threading.Event,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> list[Path]:
        raise NotImplementedError(
            "macOS `mlx-whisper` Metal 加速后端当前为预留接口（计划支持 Apple Silicon M1–M4 + ONNX 音声 VAD）。"
            "在 macOS 上目前可先运行 `uv sync --extra faster-whisper` 并选择 `faster_whisper` 后端（CPU + Accelerate）。"
        )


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
