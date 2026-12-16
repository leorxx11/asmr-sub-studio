"""Tests for ChickenRice CLI stdout progress tracking and macOS MLX transcription backend."""

import sys
import threading
import types
from pathlib import Path

import pytest

from asmr_sub_studio import config
from asmr_sub_studio.core import transcriber
from asmr_sub_studio.core.transcriber import (
    DEFAULT_MLX_MODEL_REPO,
    ChickenRiceCliBackend,
    MlxWhisperBackend,
    TranscribeRequest,
    _ChickenRiceProgressTracker,
    resolve_transcribe_model_path,
)


def test_chickenrice_real_fullwidth_vad_and_chunk_progress():
    tracker = _ChickenRiceProgressTracker(total_files=10)

    # Noisy startup boilerplate should be silently suppressed
    for noisy in (
        "Runtime hook: Set KMP_DUPLICATE_LIB_OK=TRUE to resolve OpenMP conflicts",
        "Runtime hook: Set TRANSFORMERS_NO_ADVISORY_WARNINGS=1 to suppress advisory warnings",
        "运行参数：{'model_name_or_path': 'models', 'device': 'cuda'}",
        "======================================================================",
        "⚠️  重要声明 / IMPORTANT NOTICE",
        "任何第三方非免费下载均为智商税",
        "VAD注入已停用",
    ):
        res = tracker.feed(noisy)
        assert res is not None
        assert res[2] == ""

    # Track start syncs track index & logs clean track header
    r_start = tracker.feed(r"正在处理（transcribe，1/10）：C:\tmp\01_intro.m4a")
    assert r_start is not None
    assert r_start[1] == "转录 [1/10] · VAD 扫描中"
    assert r_start[2] == "▶ [1/10] 开始转录：01_intro.m4a"
    assert r_start[3] == "info"

    # Initial global VAD scan with FULL-WIDTH Chinese parentheses （） (real infer.exe format!)
    r_vad = tracker.feed("VAD进度：7/11 块（63.6%）在 GPU (CUDA) 上")
    assert r_vad is not None
    pct_vad, detail_vad, log_vad, _ = r_vad
    assert pct_vad is not None and 0 < pct_vad < 2.0
    assert detail_vad == "转录 [1/10] · VAD 扫描 64%"
    assert log_vad == ""  # never spam console with raw VAD scan lines

    # Glued final VAD + Smart VAD plan on one CR line
    r_plan = tracker.feed(
        "VAD进度：11/11 块（100.0%）在 GPU (CUDA) 上Smart VAD split planned 12 chunk(s)"
    )
    assert r_plan is not None
    pct_plan, detail_plan, log_plan, _ = r_plan
    assert pct_plan is not None and pct_plan > pct_vad
    assert detail_plan == "转录 [1/10] · 分块 0/12"
    assert log_plan and "12 个语音块" in log_plan

    # Every chunk immediately ticks detail 1/12..12/12 while only logging clean milestones
    prev_pct = pct_plan
    logged_milestones = []
    for chunk_idx in range(1, 13):
        rc = tracker.feed("VAD进度：1/1 块（100.0%）在 GPU (CUDA) 上")
        assert rc is not None
        pct_c, detail_c, log_c, _ = rc
        assert pct_c is not None and pct_c > prev_pct
        assert detail_c == f"转录 [1/10] · 分块 {chunk_idx}/12"
        assert "VAD进度" not in (log_c or "")
        if log_c:
            logged_milestones.append(log_c)
        prev_pct = pct_c

    # 12 chunks should condense into ~4 clean milestone lines (25%, 50%, 75%, 100%)
    assert 3 <= len(logged_milestones) <= 5
    assert "12/12" in logged_milestones[-1]

    # Duration is captured silently and attached to completion log
    r_dur = tracker.feed("时长：620.50秒")
    assert r_dur is not None and r_dur[2] == ""

    r_write = tracker.feed(r"正在写入：C:\tmp\_ja_srt\01_intro.srt")
    assert r_write is not None
    assert round(r_write[0] or 0.0, 1) == 10.0
    assert r_write[1] == "已完成 1/10 轨"
    assert r_write[2] == "  ✓ [1/10] 转录完成：01_intro.srt（音频 10:20）"
    assert r_write[3] == "ok"

    # Real warnings/errors are NEVER suppressed
    assert tracker.feed("ERROR: CUDA out of memory") is None


def test_platform_default_backends_and_model_resolution(monkeypatch):
    monkeypatch.setattr(config.sys, "platform", "win32")
    assert config.default_transcribe_backend() == "chickenrice_cli"

    monkeypatch.setattr(config.sys, "platform", "darwin")
    monkeypatch.setattr(config, "_module_available", lambda name: name == "mlx_whisper")
    assert config.default_transcribe_backend() == "mlx_whisper"

    monkeypatch.setattr(config, "_module_available", lambda _name: False)
    assert config.default_transcribe_backend() == "faster_whisper"

    monkeypatch.setattr(config.sys, "platform", "linux")
    assert config.default_transcribe_backend() == "faster_whisper"

    assert resolve_transcribe_model_path("mlx_whisper", "whisper_ja") == DEFAULT_MLX_MODEL_REPO
    assert resolve_transcribe_model_path("mlx_whisper", "mlx_kotoba") == "enet45/kotoba-whisper-v2.1-mlx-fp16"
    assert resolve_transcribe_model_path("mlx_whisper", "custom", custom_model_path="my/repo") == "my/repo"


def test_mlx_whisper_backend_end_to_end_mocked(monkeypatch, tmp_path: Path):
    audio = tmp_path / "01_scene.m4a"
    audio.write_bytes(b"dummy")

    # Non-macOS should fail cleanly
    monkeypatch.setattr(transcriber.sys, "platform", "win32")
    with pytest.raises(RuntimeError, match="macOS Apple Silicon"):
        MlxWhisperBackend().run(
            TranscribeRequest(inputs=[audio], backend="mlx_whisper"),
            log_cb=lambda _m, _l="info": None,
            stop_event=threading.Event(),
        )

    # ChickenRice on macOS should also fail cleanly
    monkeypatch.setattr(transcriber.sys, "platform", "darwin")
    with pytest.raises(RuntimeError, match="Windows 专用后端"):
        ChickenRiceCliBackend().run(
            TranscribeRequest(inputs=[audio], backend="chickenrice_cli"),
            log_cb=lambda _m, _l="info": None,
            stop_event=threading.Event(),
        )

    # Mock mlx_whisper on macOS
    called = {}

    def fake_transcribe(path, **kwargs):
        called["path"] = path
        called["kwargs"] = kwargs
        return {
            "text": "おはよう、よく眠れた？",
            "segments": [
                {"start": 0.5, "end": 2.4, "text": "おはよう、"},
                {"start": 2.5, "end": 4.8, "text": "よく眠れた？"},
            ],
        }

    fake_mod = types.ModuleType("mlx_whisper")
    fake_mod.transcribe = fake_transcribe  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_whisper", fake_mod)

    # Passing a CTranslate2 directory should safely fall back to DEFAULT_MLX_MODEL_REPO
    ct2_dir = tmp_path / "ct2_model"
    ct2_dir.mkdir()
    (ct2_dir / "model.bin").write_bytes(b"ct2")

    logs: list[tuple[str, str]] = []
    progs: list[tuple[float, str]] = []
    out_files = MlxWhisperBackend().run(
        TranscribeRequest(
            inputs=[audio],
            backend="mlx_whisper",
            model_path=str(ct2_dir),
            sub_formats=["srt", "vtt"],
            output_dir=str(tmp_path),
            overwrite=True,
        ),
        log_cb=lambda m, lvl="info": logs.append((lvl, m)),
        stop_event=threading.Event(),
        progress_cb=lambda pct, detail: progs.append((pct, detail)),
    )

    assert called["kwargs"]["path_or_hf_repo"] == DEFAULT_MLX_MODEL_REPO
    assert called["kwargs"]["language"] == "ja"
    assert called["kwargs"]["condition_on_previous_text"] is False
    assert len(out_files) == 2
    assert (tmp_path / "01_scene.srt").exists()
    assert (tmp_path / "01_scene.vtt").exists()
    assert "よく眠れた？" in (tmp_path / "01_scene.vtt").read_text(encoding="utf-8")
    assert progs[-1][0] == 100.0

