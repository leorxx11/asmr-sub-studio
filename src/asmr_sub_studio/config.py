"""Cross-platform configuration management with strict secret protection."""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field


def get_project_root() -> Path:
    env_root = os.environ.get("ASMR_STUDIO_ROOT")
    if env_root:
        return Path(env_root).resolve()
    # src/asmr_sub_studio/config.py -> repo root is 3 levels up
    return Path(__file__).resolve().parents[2]


def get_data_dir() -> Path:
    env_data = os.environ.get("ASMR_STUDIO_DATA_DIR")
    if env_data:
        return Path(env_data).resolve()
    return get_project_root() / "data"


def get_settings_path() -> Path:
    return get_data_dir() / "settings.json"


def mask_secret(secret: str) -> str:
    s = (secret or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}{'*' * min(12, len(s) - 8)}{s[-4:]}"


def _find_binary(configured: str, *names: str) -> str:
    if configured and Path(configured).exists():
        return str(Path(configured))
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return configured


def _module_available(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def default_transcribe_backend() -> str:
    """Choose the best transcription backend for the current OS."""
    if sys.platform == "win32":
        return "chickenrice_cli"
    if sys.platform == "darwin" and _module_available("mlx_whisper"):
        return "mlx_whisper"
    return "faster_whisper"


class AppSettings(BaseModel):
    """Persisted in gitignored `data/settings.json`; secrets are masked in API responses."""

    # External tool & model paths (auto-detected from PATH if empty)
    infer_exe: str = ""
    whisper_ja_model_dir: str = ""
    ffmpeg_path: str = ""
    ffprobe_path: str = ""
    llama_server_path: str = ""
    sakura_gguf_path: str = ""
    default_library_dir: str = ""

    # Transcription defaults
    transcribe_backend: str = Field(default_factory=default_transcribe_backend)  # chickenrice_cli | faster_whisper | mlx_whisper
    transcribe_model_preset: str = "whisper_ja"  # whisper_ja | chickenrice | mlx_large_v3 | mlx_kotoba | custom
    transcribe_custom_model: str = ""
    transcribe_mode: str = "gpu_standard"  # gpu_standard | gpu_batch | gpu_low_vram | cpu
    transcribe_task: str = "transcribe"  # transcribe | translate
    transcribe_formats: list[str] = Field(default_factory=lambda: ["srt"])
    transcribe_overwrite: bool = False
    transcribe_max_batch_size: int = 8

    # Translation defaults
    translate_engine: str = "deepseek"  # deepseek | sakura_local | custom_api
    translate_base_url: str = "https://api.deepseek.com/v1"
    translate_model: str = "deepseek-flash"
    translate_api_key: str = ""  # NEVER serialized raw to frontend
    translate_prompt_mode: str = "general_json"  # general_json | sakura_v2
    translate_style_preset: str = "asmr_acg"  # asmr_acg | standard | custom
    translate_custom_prompt: str = ""
    translate_glossary: str = ""
    translate_enable_thinking: bool = False
    translate_full_track_context: bool = True
    translate_batch_size: int = 15
    translate_context_size: int = 6
    translate_output_style: str = "zh_only"  # zh_only | bilingual_zh_top | bilingual_ja_top
    translate_suffix: str = ""
    translate_formats: list[str] = Field(default_factory=lambda: ["vtt"])
    translate_cleanup_src_srt: bool = True
    translate_resume: bool = True
    llama_port: int = 8080
    llama_auto_stop: bool = True

    def effective_api_key(self) -> str:
        if self.translate_api_key.strip():
            return self.translate_api_key.strip()
        if "deepseek" in self.translate_base_url.lower() or "deepseek" in self.translate_model.lower():
            return os.environ.get("DEEPSEEK_API_KEY", "").strip()
        return os.environ.get("OPENAI_API_KEY", "").strip() or os.environ.get("DEEPSEEK_API_KEY", "").strip()

    def resolved_ffmpeg(self) -> str:
        local = get_project_root() / "tools" / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
        if not self.ffmpeg_path and local.exists():
            return str(local)
        return _find_binary(self.ffmpeg_path, "ffmpeg", "ffmpeg.exe")

    def resolved_ffprobe(self) -> str:
        if self.ffprobe_path and Path(self.ffprobe_path).exists():
            return self.ffprobe_path
        local = get_project_root() / "tools" / ("ffprobe.exe" if sys.platform == "win32" else "ffprobe")
        if local.exists():
            return str(local)
        ff = self.resolved_ffmpeg()
        if ff:
            sib = Path(ff).parent / ("ffprobe.exe" if sys.platform == "win32" else "ffprobe")
            if sib.exists():
                return str(sib)
        return _find_binary("", "ffprobe", "ffprobe.exe")

    def resolved_llama_server(self) -> str:
        local = get_project_root() / "llm" / "llama-cpp" / (
            "llama-server.exe" if sys.platform == "win32" else "llama-server"
        )
        if not self.llama_server_path and local.exists():
            return str(local)
        return _find_binary(self.llama_server_path, "llama-server", "llama-server.exe")

    def to_public_dict(self) -> dict[str, Any]:
        """Return settings safe for sending to the Web UI (API key strictly masked)."""
        d = self.model_dump()
        eff_key = self.effective_api_key()
        d.pop("translate_api_key", None)
        d["api_key_configured"] = bool(eff_key)
        d["api_key_masked"] = mask_secret(eff_key)
        d["api_key_source"] = (
            "local_settings"
            if self.translate_api_key.strip()
            else ("env" if eff_key else "none")
        )
        return d


def load_settings() -> AppSettings:
    load_dotenv(get_project_root() / ".env", override=False)
    path = get_settings_path()
    raw: dict[str, Any] = {}
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            raw = {}

    # Env var defaults only when settings field is blank
    env_map = {
        "infer_exe": "CHICKENRICE_INFER_EXE",
        "whisper_ja_model_dir": "WHISPER_JA_MODEL_DIR",
        "ffmpeg_path": "FFMPEG_PATH",
        "ffprobe_path": "FFPROBE_PATH",
        "llama_server_path": "LLAMA_SERVER_PATH",
        "sakura_gguf_path": "SAKURA_GGUF_PATH",
        "default_library_dir": "DEFAULT_LIBRARY_DIR",
    }
    for field_name, env_key in env_map.items():
        if not raw.get(field_name):
            val = os.environ.get(env_key, "").strip()
            if val:
                raw[field_name] = val

    return AppSettings(**raw)


def save_settings(settings: AppSettings) -> Path:
    path = get_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
    return path


def check_environment(settings: AppSettings) -> dict[str, Any]:
    ff = settings.resolved_ffmpeg()
    fp = settings.resolved_ffprobe()
    ls = settings.resolved_llama_server()
    is_win = sys.platform == "win32"
    is_mac = sys.platform == "darwin"
    is_arm = platform.machine().lower() in ("arm64", "aarch64")
    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "is_windows": is_win,
        "is_macos": is_mac,
        "is_apple_silicon": is_mac and is_arm,
        "ffmpeg": {"ok": bool(ff and Path(ff).exists()), "path": ff},
        "ffprobe": {"ok": bool(fp and Path(fp).exists()), "path": fp},
        "chickenrice_infer": {
            "ok": bool(is_win and settings.infer_exe and Path(settings.infer_exe).exists()),
            "path": settings.infer_exe,
            "windows_only": True,
        },
        "whisper_ja_model": {
            "ok": bool(
                settings.whisper_ja_model_dir
                and (Path(settings.whisper_ja_model_dir) / "model.bin").exists()
            ),
            "path": settings.whisper_ja_model_dir,
        },
        "faster_whisper_py": {"ok": _module_available("faster_whisper")},
        "mlx_whisper": {"ok": _module_available("mlx_whisper"), "macos_only": True},
        "llama_server": {"ok": bool(ls and Path(ls).exists()), "path": ls},
        "sakura_gguf": {
            "ok": bool(settings.sakura_gguf_path and Path(settings.sakura_gguf_path).exists()),
            "path": settings.sakura_gguf_path,
        },
        "api_key_configured": bool(settings.effective_api_key()),
    }
