"""Cross-platform subtitle parser/writer, DeepSeek/OpenAI JSON translator, and local SakuraLLM manager."""

from __future__ import annotations

import io
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

SRT_TS_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)
VTT_SHORT_TS_RE = re.compile(
    r"(\d{1,2}):(\d{2})[.,](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2})[.,](\d{1,3})"
)
LRC_LINE_RE = re.compile(r"^\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\](.*)$")
THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
DEGEN_RE = re.compile(r"(.{2,12}?)\1{5,}")


DEFAULT_GENERAL_PROMPTS: dict[str, str] = {
    "asmr_acg": (
        "你是一位资深日系二次元、Galgame 与音声（ASMR）字幕汉化专家，精通将日语亲密口语本地化为自然动人的简体中文。\n"
        "请遵守以下规则：\n"
        "1. 整体文风贴合日系轻小说与高质量汉化组习惯：语言细腻、自然、有画面感与亲密氛围，避免生硬书面语、说教感或刻意淡化原文情绪。\n"
        "2. 忠实保留日语中的语气词、撒娇尾音、停顿省略号与拟声/呼吸感（如「んっ」「はぁっ」「ちゅっ」自然译为「嗯……」「哈啊……」「啾……」等），贴合说话人的情绪起伏。\n"
        "3. 结合全轨剧情与紧邻前文，准确统一人物称呼、人称代词与语气，不遗漏或篡改原意；若语音转写有明显同音错别字，结合语境合理修正后再翻。\n"
        "4. 严格遵循术语表中的指定译法；严禁添加任何解释、免责声明或多余文字。\n"
        '5. 必须严格返回合法 JSON 对象，格式为 {"translations": {"1": "译文1", "2": "译文2", ...}}，'
        "键名与输入编号 1..N 完全一一对应，不可合并、拆分或遗漏。"
    ),
    "standard": (
        "你是一位资深日译中字幕翻译专家，擅长动画、日剧、访谈与视频对白的自然口语本地化。\n"
        "请遵守以下规则：\n"
        "1. 结合全局剧情与前文语境准确把握人物关系、称呼、语气与潜台词，中文表达干练自然、流畅易读，避免机翻腔。\n"
        "2. 如日文语音转写存在明显同音错别字，可结合上下文合理推断原意后再翻译。\n"
        "3. 严格遵循术语表中的译名与用词要求，不要擅自省略或添加无关说明。\n"
        '4. 必须严格返回合法 JSON 对象，格式为 {"translations": {"1": "译文1", "2": "译文2", ...}}，'
        "键名与输入编号 1..N 完全一一对应，不可合并、拆分或遗漏。"
    ),
}


@dataclass
class SubEntry:
    index: int
    start_ms: int
    end_ms: int
    text: str


def kill_process_tree(pid: int) -> None:
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW,
        )
    else:
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except Exception:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass


def _to_ms(h: int, m: int, s: int, ms_str: str) -> int:
    ms = int(ms_str.ljust(3, "0")[:3])
    return ((h * 3600) + (m * 60) + s) * 1000 + ms


def format_srt_ms(ms: int) -> str:
    ms = max(0, int(ms))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, millis = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{millis:03d}"


def format_vtt_ms(ms: int) -> str:
    ms = max(0, int(ms))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, millis = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{millis:03d}"


def format_lrc_ms(ms: int) -> str:
    ms = max(0, int(ms))
    total_min, rem = divmod(ms, 60_000)
    s, millis = divmod(rem, 1000)
    return f"[{total_min:02d}:{s:02d}.{millis // 10:02d}]"


def read_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030", "shift_jis"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_subtitle_file(path: Path) -> list[SubEntry]:
    ext = path.suffix.lower()
    content = read_text_auto(path).replace("\r\n", "\n").replace("\r", "\n")

    if ext == ".lrc":
        raw_items: list[tuple[int, str]] = []
        for line in content.split("\n"):
            m = LRC_LINE_RE.match(line.strip())
            if m:
                mm = int(m.group(1))
                ss = int(m.group(2))
                frac = m.group(3) or "0"
                ms = int(frac.ljust(3, "0")[:3]) if len(frac) == 3 else int(frac.ljust(2, "0")[:2]) * 10
                txt = m.group(4).strip()
                if txt:
                    raw_items.append((mm * 60_000 + ss * 1000 + ms, txt))
        entries: list[SubEntry] = []
        for idx, (start_ms, txt) in enumerate(raw_items, start=1):
            end_ms = raw_items[idx][0] if idx < len(raw_items) else start_ms + 3000
            if end_ms <= start_ms:
                end_ms = start_ms + 2000
            entries.append(SubEntry(idx, start_ms, end_ms, txt))
        return entries

    blocks = re.split(r"\n{2,}", content.strip())
    entries = []
    idx_counter = 1
    for blk in blocks:
        lines = [ln.strip() for ln in blk.split("\n") if ln.strip()]
        if not lines:
            continue
        if lines[0].upper().startswith("WEBVTT") or lines[0].upper().startswith("NOTE"):
            continue
        ts_idx = -1
        start_ms = 0
        end_ms = 0
        for i, ln in enumerate(lines):
            m = SRT_TS_RE.search(ln)
            if m:
                start_ms = _to_ms(int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4))
                end_ms = _to_ms(int(m.group(5)), int(m.group(6)), int(m.group(7)), m.group(8))
                ts_idx = i
                break
            m2 = VTT_SHORT_TS_RE.search(ln)
            if m2:
                start_ms = _to_ms(0, int(m2.group(1)), int(m2.group(2)), m2.group(3))
                end_ms = _to_ms(0, int(m2.group(4)), int(m2.group(5)), m2.group(6))
                ts_idx = i
                break
        if ts_idx == -1:
            continue
        text = " ".join(lines[ts_idx + 1 :]).strip()
        entries.append(SubEntry(idx_counter, start_ms, end_ms, text))
        idx_counter += 1
    return entries


def write_subtitle_outputs(
    entries: list[SubEntry],
    translations: list[str],
    out_base: Path,
    style: str = "zh_only",
    write_vtt: bool = True,
    write_srt: bool = False,
    write_lrc: bool = False,
    write_txt: bool = False,
) -> list[Path]:
    """Write subtitle outputs safely using string suffix append (preserves dots inside track names)."""
    out_base.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def format_text(ja: str, zh: str) -> str:
        zh = zh.strip() or ja.strip()
        if style == "bilingual_zh_top":
            return f"{zh}\n{ja}"
        if style == "bilingual_ja_top":
            return f"{ja}\n{zh}"
        return zh

    if write_vtt:
        vtt_path = Path(f"{out_base}.vtt")
        parts = ["WEBVTT\n"]
        for ent, zh in zip(entries, translations):
            body = format_text(ent.text, zh)
            parts.append(f"{format_vtt_ms(ent.start_ms)} --> {format_vtt_ms(ent.end_ms)}\n{body}\n")
        vtt_path.write_text("\n".join(parts), encoding="utf-8")
        written.append(vtt_path)

    if write_srt:
        srt_path = Path(f"{out_base}.srt")
        parts = []
        for i, (ent, zh) in enumerate(zip(entries, translations), start=1):
            body = format_text(ent.text, zh)
            parts.append(f"{i}\n{format_srt_ms(ent.start_ms)} --> {format_srt_ms(ent.end_ms)}\n{body}\n")
        srt_path.write_text("\n".join(parts), encoding="utf-8")
        written.append(srt_path)

    if write_lrc:
        lrc_path = Path(f"{out_base}.lrc")
        lines = []
        for ent, zh in zip(entries, translations):
            zh_clean = zh.replace("\n", " ").strip() or ent.text.strip()
            if style == "bilingual_zh_top":
                txt = f"{zh_clean} / {ent.text}"
            elif style == "bilingual_ja_top":
                txt = f"{ent.text} / {zh_clean}"
            else:
                txt = zh_clean
            lines.append(f"{format_lrc_ms(ent.start_ms)}{txt}")
        lrc_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(lrc_path)

    if write_txt:
        txt_path = Path(f"{out_base}.txt")
        lines = [format_text(ent.text, zh) for ent, zh in zip(entries, translations)]
        txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(txt_path)

    return written


def _is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


_HTTP_CLIENTS: dict[bool, Any] = {}
_HTTP_CLIENT_LOCK = threading.Lock()


def _get_httpx_client(local: bool):
    if httpx is None:
        return None
    with _HTTP_CLIENT_LOCK:
        client = _HTTP_CLIENTS.get(local)
        if client is None or client.is_closed:
            client = httpx.Client(
                trust_env=not local,
                limits=httpx.Limits(max_keepalive_connections=8, max_connections=16, keepalive_expiry=60.0),
                follow_redirects=True,
            )
            _HTTP_CLIENTS[local] = client
        return client


def http_json(
    url: str,
    payload: dict | None = None,
    api_key: str = "",
    timeout: float = 180.0,
) -> dict:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    local = _is_local_url(url)
    client = _get_httpx_client(local)
    if client is not None:
        method = "POST" if payload is not None else "GET"
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        for attempt in range(2):
            try:
                resp = client.request(
                    method,
                    url,
                    content=body_bytes,
                    headers=headers,
                    timeout=timeout,
                )
                if resp.status_code >= 400:
                    raise HTTPError(
                        url,
                        resp.status_code,
                        resp.reason_phrase or f"HTTP {resp.status_code}",
                        dict(resp.headers),  # type: ignore[arg-type]
                        io.BytesIO(resp.content),
                    )
                raw = resp.content.decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}
            except HTTPError:
                raise
            except httpx.RemoteProtocolError as exc:
                # Stale keep-alive socket closed by upstream: retry once seamlessly
                if attempt == 0:
                    continue
                raise URLError(str(exc)) from exc
            except httpx.HTTPError as exc:
                raise URLError(str(exc)) from exc

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if local
        else urllib.request.build_opener()
    )
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


def parse_glossary_for_sakura(raw_glossary: str) -> str:
    out = []
    for line in raw_glossary.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        if "->" in line:
            out.append(line)
        elif "=" in line:
            src, rest = line.split("=", 1)
            out.append(f"{src.strip()}->{rest.strip()}")
        elif "：" in line:
            src, rest = line.split("：", 1)
            out.append(f"{src.strip()}->{rest.strip()}")
        elif ":" in line:
            src, rest = line.split(":", 1)
            out.append(f"{src.strip()}->{rest.strip()}")
        else:
            out.append(line)
    return "\n".join(out)


def _clean_model_output(text: str) -> str:
    return THINK_TAG_RE.sub("", text).strip()


def _has_degeneration(lines: list[str], src_lines: list[str] | None = None) -> bool:
    for idx, ln in enumerate(lines):
        if len(ln) > 25 and DEGEN_RE.search(ln):
            if src_lines and idx < len(src_lines) and len(src_lines[idx]) > 20 and DEGEN_RE.search(src_lines[idx]):
                continue
            return True
    return False


def _extract_json_object(text: str) -> dict | None:
    cleaned = _clean_model_output(text)
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


class LlamaServerManager:
    """Cross-platform lifecycle manager for local llama-server (Windows CUDA / macOS Metal / Linux)."""

    def __init__(self, server_exe: Path | None = None, port: int = 8080):
        self.server_exe = server_exe
        self.port = port
        self.process: subprocess.Popen | None = None
        self.current_model: Path | None = None
        self._lock = threading.Lock()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def is_healthy(self, timeout: float = 1.5) -> bool:
        try:
            data = http_json(f"http://127.0.0.1:{self.port}/health", timeout=timeout)
            return str(data.get("status", "")).lower() in ("ok", "no slot available")
        except Exception:
            return False

    def ensure_started(
        self,
        model_path: Path,
        server_exe: Path | None = None,
        ctx_size: int = 4096,
        log_cb: Callable[[str, str], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> bool:
        with self._lock:
            if server_exe is not None:
                self.server_exe = server_exe
            if self.is_healthy():
                if self.process is None or self.current_model == model_path:
                    if log_cb:
                        log_cb(f"Local llama-server on port {self.port} is already running.", "info")
                    return True
                self._stop_locked()

            if not self.server_exe or not self.server_exe.exists():
                raise FileNotFoundError(f"llama-server not found: {self.server_exe}")
            if not model_path.exists():
                raise FileNotFoundError(f"GGUF model not found: {model_path}")

            cmd = [
                str(self.server_exe),
                "-m",
                str(model_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "-fit",
                "on",
                "-c",
                str(ctx_size),
                "-fa",
                "on",
                "-ctk",
                "q8_0",
                "-ctv",
                "q8_0",
                "--reasoning",
                "off",
                "--no-webui",
            ]
            if log_cb:
                log_cb(f"Starting local llama-server with {model_path.name}...", "info")

            kwargs: dict = {
                "cwd": str(self.server_exe.parent),
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.PIPE,
            }
            if sys.platform == "win32":
                kwargs["creationflags"] = CREATE_NO_WINDOW
            else:
                kwargs["start_new_session"] = True

            self.process = subprocess.Popen(cmd, **kwargs)
            self.current_model = model_path

            stderr_tail: list[str] = []

            def _drain(pipe):
                try:
                    for raw in iter(pipe.readline, b""):
                        ln = raw.decode("utf-8", errors="replace").strip()
                        if ln:
                            stderr_tail.append(ln)
                            if len(stderr_tail) > 30:
                                stderr_tail.pop(0)
                except Exception:
                    pass

            if self.process.stderr is not None:
                threading.Thread(target=_drain, args=(self.process.stderr,), daemon=True).start()

            deadline = time.time() + 120.0
            while time.time() < deadline:
                if stop_event and stop_event.is_set():
                    self._stop_locked()
                    return False
                if self.process.poll() is not None:
                    rc = self.process.returncode
                    self._stop_locked()
                    raise RuntimeError(f"llama-server exited early (code {rc}):\n" + "\n".join(stderr_tail[-10:]))
                if self.is_healthy(timeout=1.5):
                    if log_cb:
                        log_cb(f"Local llama-server ready on http://127.0.0.1:{self.port}.", "ok")
                    return True
                time.sleep(0.5)

            self._stop_locked()
            raise TimeoutError("Timed out waiting for llama-server (120s):\n" + "\n".join(stderr_tail[-10:]))

    def _stop_locked(self) -> None:
        if self.process is not None:
            kill_process_tree(self.process.pid)
            self.process = None
            self.current_model = None

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()


class SubtitleTranslator:
    """Subtitle translator supporting Sakura v2.0 and DeepSeek/OpenAI JSON protocols."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key: str = "",
        prompt_mode: str = "general_json",
        glossary: str = "",
        custom_system_prompt: str = "",
        batch_size: int = 15,
        context_size: int = 6,
        enable_thinking: bool = False,
        full_track_context: bool = True,
        ffprobe_exe: Path | None = None,
        timeout: float = 180.0,
        log_cb: Callable[[str, str], None] | None = None,
        progress_cb: Callable[[int, int, float, dict[str, int]], None] | None = None,
        stop_event: threading.Event | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.prompt_mode = prompt_mode
        self.glossary = glossary.strip()
        self.custom_system_prompt = custom_system_prompt.strip()
        self.batch_size = max(1, int(batch_size))
        self.context_size = max(0, int(context_size))
        self.enable_thinking = bool(enable_thinking)
        self.full_track_context = bool(full_track_context)
        self.ffprobe_exe = ffprobe_exe
        self.timeout = timeout
        self.log_cb = log_cb
        self.progress_cb = progress_cb
        self.stop_event = stop_event or threading.Event()
        self._json_mode_supported = True
        self._thinking_param_supported = True
        self._full_track_text = ""
        self._work_metadata = ""
        self._current_track_label = ""
        self._media_metadata = ""
        self._last_fail_reason = ""
        self._last_call_usage: dict[str, int] = {}
        self.usage_stats: dict[str, int] = {
            "api_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "cache_hit_tokens": 0,
            "total_tokens": 0,
        }

    def _is_deepseek_api(self) -> bool:
        return "deepseek" in self.base_url.lower() or "deepseek" in self.model_name.lower()

    def format_usage_summary(self) -> str:
        s = self.usage_stats
        hit_pct = (s["cache_hit_tokens"] * 100.0 / s["prompt_tokens"]) if s["prompt_tokens"] > 0 else 0.0
        return (
            f"Token 统计：请求 {s['api_calls']} 次 | "
            f"输入 {s['prompt_tokens']:,}（缓存命中 {s['cache_hit_tokens']:,} / {hit_pct:.1f}%）| "
            f"输出 {s['completion_tokens']:,}（含思考 {s['reasoning_tokens']:,}）| "
            f"总计 {s['total_tokens']:,} tokens"
        )

    def _record_usage(self, resp: dict) -> None:
        self.usage_stats["api_calls"] += 1
        self._last_call_usage = {}
        usage = resp.get("usage")
        if not isinstance(usage, dict):
            return
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        tt = int(usage.get("total_tokens") or (pt + ct))
        hit = int(usage.get("prompt_cache_hit_tokens") or 0)
        if hit == 0 and isinstance(usage.get("prompt_tokens_details"), dict):
            hit = int(usage["prompt_tokens_details"].get("cached_tokens") or 0)
        rt = 0
        if isinstance(usage.get("completion_tokens_details"), dict):
            rt = int(usage["completion_tokens_details"].get("reasoning_tokens") or 0)
        self._last_call_usage = {"prompt_tokens": pt, "cache_hit_tokens": hit, "completion_tokens": ct}
        self.usage_stats["prompt_tokens"] += pt
        self.usage_stats["completion_tokens"] += ct
        self.usage_stats["reasoning_tokens"] += rt
        self.usage_stats["cache_hit_tokens"] += hit
        self.usage_stats["total_tokens"] += tt

    def _log(self, msg: str, level: str = "info") -> None:
        if self.log_cb:
            self.log_cb(msg, level)

    def _chat_completion(
        self,
        messages: list[dict],
        temperature: float,
        top_p: float,
        frequency_penalty: float = 0.0,
        max_tokens: int = 2048,
        use_json_format: bool = False,
    ) -> tuple[str, str]:
        endpoint = f"{self.base_url}/chat/completions"
        payload: dict = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if not (self._is_deepseek_api() and self.enable_thinking):
            payload["top_p"] = top_p
        if frequency_penalty > 0:
            payload["frequency_penalty"] = frequency_penalty
        if use_json_format and self._json_mode_supported:
            payload["response_format"] = {"type": "json_object"}
        if self._is_deepseek_api() and self._thinking_param_supported and self.prompt_mode != "sakura_v2":
            payload["thinking"] = {"type": "enabled" if self.enable_thinking else "disabled"}

        try:
            resp = http_json(endpoint, payload=payload, api_key=self.api_key, timeout=self.timeout)
        except HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            low = body.lower()
            retried = False
            if use_json_format and exc.code == 400 and "response_format" in low:
                self._json_mode_supported = False
                payload.pop("response_format", None)
                retried = True
            if "thinking" in payload and exc.code == 400 and "thinking" in low:
                self._thinking_param_supported = False
                payload.pop("thinking", None)
                retried = True
            if retried:
                resp = http_json(endpoint, payload=payload, api_key=self.api_key, timeout=self.timeout)
            else:
                raise RuntimeError(f"HTTP {exc.code}: {body[:400]}") from exc
        except URLError as exc:
            raise RuntimeError(f"Network error: {exc.reason}") from exc

        self._record_usage(resp)
        choices = resp.get("choices") or []
        if not choices:
            raise RuntimeError(f"No valid choices returned: {str(resp)[:300]}")
        ch = choices[0]
        msg = ch.get("message") or {}
        return str(msg.get("content") or ""), str(ch.get("finish_reason") or "")

    def _collect_work_metadata(self, input_path: Path) -> str:
        """Collect work-level metadata that stays 100% byte-identical across all tracks of a work."""
        lines: list[str] = []
        manifest_path = input_path.parent / "chapters.json"
        if manifest_path.exists():
            try:
                mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
                tags = mdata.get("tags")
                if isinstance(tags, dict) and tags:
                    lines.append("媒体标签：" + json.dumps(tags, ensure_ascii=False, sort_keys=True))
                ch_lines = []
                for rec in (mdata.get("chapters") or [])[:80]:
                    s_ms = int(rec.get("start_ms") or 0)
                    title = str(rec.get("title") or "").strip()
                    if title:
                        ch_lines.append(f"[{format_srt_ms(s_ms)[:8]}] {title}")
                if ch_lines:
                    lines.append("章节目录：\n" + "\n".join(ch_lines))
                    return "\n".join(lines)
            except Exception:
                pass

        if self.ffprobe_exe and self.ffprobe_exe.exists():
            media_exts = (".m4a", ".mp3", ".flac", ".wav", ".aac", ".ogg", ".mp4", ".mkv", ".mov", ".webm")
            for ext in media_exts:
                cand = Path(f"{input_path.with_suffix('')}{ext}")
                if not cand.exists():
                    cand = input_path.with_suffix(ext)
                if cand.exists():
                    try:
                        res = subprocess.run(
                            [
                                str(self.ffprobe_exe),
                                "-v",
                                "quiet",
                                "-print_format",
                                "json",
                                "-show_format",
                                "-show_chapters",
                                str(cand),
                            ],
                            capture_output=True,
                            creationflags=CREATE_NO_WINDOW,
                        )
                        if res.returncode == 0:
                            info = json.loads(res.stdout.decode("utf-8", errors="replace") or "{}")
                            tags = (info.get("format") or {}).get("tags") or {}
                            useful = {
                                k: v
                                for k, v in tags.items()
                                if k.lower() in ("title", "album", "artist", "album_artist", "description", "synopsis")
                                and str(v).strip()
                            }
                            if useful:
                                lines.append("媒体标签：" + json.dumps(useful, ensure_ascii=False, sort_keys=True))
                            ch_lines = []
                            for ch in (info.get("chapters") or [])[:80]:
                                t = str(
                                    (ch.get("tags") or {}).get("title")
                                    or (ch.get("tags") or {}).get("TITLE")
                                    or ""
                                ).strip()
                                if t:
                                    s_ms = int(round(float(ch.get("start_time", 0)) * 1000))
                                    ch_lines.append(f"[{format_srt_ms(s_ms)[:8]}] {t}")
                            if ch_lines:
                                lines.append("文件内置章节：\n" + "\n".join(ch_lines))
                            if lines:
                                return "\n".join(lines)
                    except Exception:
                        pass
                    break
        return "\n".join(lines)

    def _build_general_system_prompt(self) -> str:
        """Build system prompt strictly ordered from most-static to most-dynamic for DeepSeek prefix caching.

        Prefix stability hierarchy:
        1. base_prompt         (identical across ALL works & tracks)
        2. glossary            (identical across ALL works & tracks)
        3. _work_metadata      (identical across ALL tracks of the same work)
        4. _current_track_label + _full_track_text (identical across all batches of one track)
        """
        base_prompt = self.custom_system_prompt or DEFAULT_GENERAL_PROMPTS["asmr_acg"]
        if "translations" not in base_prompt.lower() or "json" not in base_prompt.lower():
            base_prompt += (
                "\n\n【输出格式要求】必须严格返回合法 JSON 对象，格式为 "
                '{"translations": {"1": "译文1", "2": "译文2", ...}}，'
                "键名必须与输入编号 1..N 完全一一对应，不可合并、拆分或遗漏。"
            )
        parts = [base_prompt]
        if self.glossary:
            parts.append(f"【术语表 / 作品背景与偏好译词】\n{self.glossary}")
        if self._work_metadata:
            parts.append(
                "【作品元数据（供自行推断作品背景、角色官方译名与全局章节，切勿直接输出元数据）】\n"
                + self._work_metadata
            )
        track_tail: list[str] = []
        if self._current_track_label:
            track_tail.append(self._current_track_label)
        if self._full_track_text:
            track_tail.append(
                "【本音轨完整日文原文（仅作全局剧情与前后呼应参考，切勿整篇重复翻译，每次只需翻译 user 消息中指定的当前批次）】\n"
                + self._full_track_text
            )
        if track_tail:
            parts.append("\n\n".join(track_tail))
        return "\n\n".join(parts)

    def _translate_batch_sakura(
        self,
        ja_lines: list[str],
        prev_ja: list[str],
        prev_zh: list[str],
        retry_penalty: float = 0.0,
    ) -> list[str] | None:
        self._last_fail_reason = ""
        safe_lines = [ln.replace("\n", " ").strip() for ln in ja_lines]
        ja_block = "\n".join(safe_lines)

        sakura_dict = parse_glossary_for_sakura(self.glossary)
        if sakura_dict:
            user_prompt = (
                "根据以下术语表（可以为空）：\n"
                + sakura_dict
                + "\n将下面的日文文本根据对应关系和备注翻译成中文："
                + ja_block
            )
        else:
            user_prompt = "将下面的日文文本翻译成中文：" + ja_block

        messages: list[dict] = []
        if prev_ja and prev_zh and len(prev_ja) == len(prev_zh):
            p_ja = "\n".join(x.replace("\n", " ").strip() for x in prev_ja)
            p_zh = "\n".join(x.replace("\n", " ").strip() for x in prev_zh)
            messages.append({"role": "user", "content": "将下面的日文文本翻译成中文：" + p_ja})
            messages.append({"role": "assistant", "content": p_zh})
        messages.append({"role": "user", "content": user_prompt})

        raw, finish_reason = self._chat_completion(
            messages=messages,
            temperature=0.1 if retry_penalty == 0 else 0.25,
            top_p=0.3 if retry_penalty == 0 else 0.5,
            frequency_penalty=retry_penalty,
            max_tokens=max(512, len(ja_block) * 3),
            use_json_format=False,
        )
        cleaned = _clean_model_output(raw)
        out_lines = [ln.strip() for ln in cleaned.split("\n")]
        if len(out_lines) != len(safe_lines):
            non_empty = [ln for ln in out_lines if ln]
            if len(non_empty) == len(safe_lines):
                out_lines = non_empty

        if finish_reason == "length":
            self._last_fail_reason = "输出达到 max_tokens 上限被截断"
            return None
        if len(out_lines) != len(safe_lines):
            self._last_fail_reason = f"返回行数不匹配（期望 {len(safe_lines)}，实际 {len(out_lines)}）"
            return None
        if _has_degeneration(out_lines, safe_lines):
            self._last_fail_reason = "检测到异常复读退化"
            return None
        return out_lines

    def _translate_batch_general_json(
        self,
        ja_lines: list[str],
        prev_ja: list[str],
        prev_zh: list[str],
        retry_penalty: float = 0.0,
    ) -> list[str] | None:
        self._last_fail_reason = ""
        sys_prompt = self._build_general_system_prompt()

        sections = []
        if prev_ja and prev_zh and len(prev_ja) == len(prev_zh):
            ctx_lines = [f"- 日: {j}  =>  中: {z}" for j, z in zip(prev_ja, prev_zh)]
            sections.append("【紧邻前文已译参考（保持人称与语气连贯，不要重复输出）】\n" + "\n".join(ctx_lines))

        numbered = {str(i + 1): ln.replace("\n", " ").strip() for i, ln in enumerate(ja_lines)}
        sections.append(
            "【待翻译日文字幕（请逐条翻译并按原编号输出 JSON）】\n"
            + json.dumps(numbered, ensure_ascii=False, indent=2)
        )

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "\n\n".join(sections)},
        ]

        base_tokens = max(2048, sum(len(x) for x in ja_lines) * 4 + 512)
        max_tokens = max(8192, base_tokens) if self.enable_thinking else min(8192, base_tokens)

        raw, finish_reason = self._chat_completion(
            messages=messages,
            temperature=0.5 if retry_penalty == 0 else 0.7,
            top_p=0.9,
            frequency_penalty=retry_penalty,
            max_tokens=max_tokens,
            use_json_format=True,
        )
        if finish_reason == "length":
            self._last_fail_reason = f"输出达到 max_tokens({max_tokens}) 上限被截断"
            return None

        obj = _extract_json_object(raw)
        if not obj:
            self._last_fail_reason = "返回内容无法解析为合法 JSON"
            return None
        mapping = obj.get("translations") if isinstance(obj.get("translations"), dict) else obj
        if not isinstance(mapping, dict):
            self._last_fail_reason = "JSON 结构缺少 translations 对象"
            return None

        result: list[str] = []
        missing = []
        for i in range(1, len(ja_lines) + 1):
            val = mapping.get(str(i))
            if val is None:
                missing.append(str(i))
            else:
                result.append(str(val).strip())
        if missing:
            self._last_fail_reason = f"JSON 缺少编号：{','.join(missing[:6])}"
            return None
        if _has_degeneration(result, ja_lines):
            self._last_fail_reason = "检测到异常复读退化"
            return None
        return result

    def _translate_slice_reliable(
        self,
        ja_lines: list[str],
        prev_ja: list[str],
        prev_zh: list[str],
    ) -> list[str]:
        if self.stop_event.is_set():
            raise InterruptedError("Stopped by user")

        fn = (
            self._translate_batch_sakura
            if self.prompt_mode == "sakura_v2"
            else self._translate_batch_general_json
        )

        last_err: Exception | None = None
        for attempt, penalty in enumerate((0.0, 0.2), start=1):
            if self.stop_event.is_set():
                raise InterruptedError("Stopped by user")
            try:
                res = fn(ja_lines, prev_ja, prev_zh, retry_penalty=penalty)
                if res is not None:
                    return res
                reason = self._last_fail_reason or "对齐校验未通过"
                self._log(f"[重试 {attempt}/2] 本批({len(ja_lines)}句){reason}，自动重试...", "warn")
            except Exception as exc:
                last_err = exc
                self._log(f"[重试 {attempt}/2] 请求异常：{exc}", "warn")
                if attempt < 2:
                    time.sleep(2.0)

        if len(ja_lines) > 1:
            mid = len(ja_lines) // 2
            self._log(f"[自动拆批] 将 {len(ja_lines)} 句拆为 {mid} + {len(ja_lines) - mid} 句重试...", "warn")
            left = self._translate_slice_reliable(ja_lines[:mid], prev_ja, prev_zh)
            next_prev_ja = (prev_ja + ja_lines[:mid])[-self.context_size :] if self.context_size > 0 else []
            next_prev_zh = (prev_zh + left)[-self.context_size :] if self.context_size > 0 else []
            right = self._translate_slice_reliable(ja_lines[mid:], next_prev_ja, next_prev_zh)
            return left + right

        if last_err is not None:
            self._log(f"[单句异常，保留原文] {ja_lines[0][:30]}... ({last_err})", "err")
            return [ja_lines[0]]
        try:
            raw, _ = self._chat_completion(
                messages=[{"role": "user", "content": "将下面的日文文本翻译成中文：" + ja_lines[0]}],
                temperature=0.2,
                top_p=0.5,
                frequency_penalty=0.25,
                max_tokens=512,
                use_json_format=False,
            )
            one = _clean_model_output(raw).replace("\n", " ").strip()
            return [one or ja_lines[0]]
        except Exception:
            return [ja_lines[0]]

    def translate_file(
        self,
        input_path: Path,
        output_base: Path,
        style: str = "zh_only",
        write_vtt: bool = True,
        write_srt: bool = False,
        write_lrc: bool = False,
        write_txt: bool = False,
        resume: bool = True,
    ) -> list[Path]:
        entries = parse_subtitle_file(input_path)
        total = len(entries)
        if total == 0:
            raise ValueError(f"No valid subtitle entries found in {input_path.name}")

        self._work_metadata = ""
        self._current_track_label = ""
        self._media_metadata = ""
        has_meta = False
        if self.prompt_mode == "general_json":
            self._work_metadata = self._collect_work_metadata(input_path)
            self._current_track_label = f"当前音轨文件：{input_path.name}"
            self._media_metadata = self._work_metadata
            has_meta = bool(self._work_metadata)

        self._full_track_text = ""
        ctx_tag = ""
        if self.prompt_mode == "general_json" and self.full_track_context:
            if total <= self.batch_size:
                ctx_tag = " · 单批直译（免重复前缀）"
            else:
                total_chars = sum(len(e.text) for e in entries)
                if total_chars <= 35000:
                    self._full_track_text = "\n".join(
                        f"{idx}: {e.text.replace(chr(10), ' ').strip()}" for idx, e in enumerate(entries, start=1)
                    )
                    ctx_tag = f" · 全轨缓存 {total_chars:,} 字"
                else:
                    ctx_tag = " · 滑动窗口上下文"
                    self._log(f"  ├ 全文较长（{total_chars:,} 字 > 35,000），回退为滑动窗口上下文", "warn")

        ckpt_path = Path(f"{output_base}.progress.json")
        done_map: dict[int, str] = {}
        if resume and ckpt_path.exists():
            try:
                saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
                if saved.get("total") == total and isinstance(saved.get("translations"), dict):
                    done_map = {int(k): str(v) for k, v in saved["translations"].items()}
                    if done_map:
                        self._log(f"  ├ 恢复断点进度：{len(done_map)}/{total} 句", "info")
            except Exception:
                done_map = {}

        start_ts = time.time()
        initial_done = len(done_map)
        meta_tag = " · 含章节元数据" if has_meta else ""
        think_tag = ""
        if self._is_deepseek_api() and self.prompt_mode != "sakura_v2":
            think_tag = " · 思考开" if self.enable_thinking else ""
        self._log(
            f"  ├ 共 {total} 句（{self.batch_size} 句/批{ctx_tag}{meta_tag}{think_tag}）",
            "log",
        )

        if self.progress_cb:
            self.progress_cb(len(done_map), total, 0.0, dict(self.usage_stats))

        batch_no = 0
        i = 0
        while i < total:
            if self.stop_event.is_set():
                raise InterruptedError("已手动停止（断点已保存）")
            if i in done_map:
                i += 1
                continue

            batch_no += 1
            batch_indices: list[int] = []
            while i < total and len(batch_indices) < self.batch_size and i not in done_map:
                batch_indices.append(i)
                i += 1

            first_idx = batch_indices[0]
            prev_ja: list[str] = []
            prev_zh: list[str] = []
            if self.context_size > 0 and first_idx > 0:
                for c_idx in range(max(0, first_idx - self.context_size), first_idx):
                    if c_idx in done_map:
                        prev_ja.append(entries[c_idx].text)
                        prev_zh.append(done_map[c_idx])

            batch_ja = [entries[idx].text for idx in batch_indices]
            batch_zh = self._translate_slice_reliable(batch_ja, prev_ja, prev_zh)

            for idx, zh in zip(batch_indices, batch_zh):
                done_map[idx] = zh

            try:
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                ckpt_path.write_text(
                    json.dumps(
                        {"total": total, "translations": {str(k): v for k, v in done_map.items()}},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            except Exception:
                pass

            done_cnt = len(done_map)
            elapsed = time.time() - start_ts
            newly_done = max(1, done_cnt - initial_done)
            eta = (elapsed / newly_done) * (total - done_cnt)

            if self.progress_cb:
                self.progress_cb(done_cnt, total, eta, dict(self.usage_stats))

            cache_tag = ""
            if self.prompt_mode == "general_json" and self._last_call_usage.get("prompt_tokens", 0) > 0:
                pt = self._last_call_usage["prompt_tokens"]
                hit = self._last_call_usage.get("cache_hit_tokens", 0)
                if hit > 0:
                    cache_tag = f" · 缓存 {hit * 100.0 / pt:.0f}%"
                else:
                    cache_tag = " · 冷启动" if batch_no == 1 else " · 未命中"

            self._log(
                f"  ├ [{done_cnt}/{total} · {done_cnt * 100 / total:4.1f}% · 约剩 {eta:.0f}s{cache_tag}] "
                f"{batch_ja[0][:22]} → {batch_zh[0][:28]}",
                "log",
            )

        ordered_zh = [done_map.get(idx, entries[idx].text) for idx in range(total)]
        written = write_subtitle_outputs(
            entries=entries,
            translations=ordered_zh,
            out_base=output_base,
            style=style,
            write_vtt=write_vtt,
            write_srt=write_srt,
            write_lrc=write_lrc,
            write_txt=write_txt,
        )

        try:
            if ckpt_path.exists():
                ckpt_path.unlink()
        except Exception:
            pass

        elapsed_total = max(0.1, time.time() - start_ts)
        out_names = ", ".join(w.name for w in written)
        self._log(f"  ✓ 译文写出：{out_names}（{total} 句，耗时 {elapsed_total:.1f}s）", "ok")
        return written
