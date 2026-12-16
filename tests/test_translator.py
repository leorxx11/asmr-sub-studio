"""Unit tests for SubtitleTranslator (DeepSeek JSON, Sakura v2, VTT output, token stats)."""

import http.server
import json
import threading
from pathlib import Path

import pytest

from asmr_sub_studio.core.transcriber import MlxWhisperBackend, TranscribeRequest
from asmr_sub_studio.core.translator import (
    SubEntry,
    SubtitleTranslator,
    parse_subtitle_file,
    write_subtitle_outputs,
)


def test_write_vtt_preserves_dots_in_stem(tmp_path: Path):
    out_base = tmp_path / "01_1. Opening...!"
    entries = [SubEntry(1, 1500, 3200, "おはよう")]
    written = write_subtitle_outputs(entries, ["早上好"], out_base, write_vtt=True)
    assert len(written) == 1
    assert written[0].name == "01_1. Opening...!.vtt"
    txt = written[0].read_text(encoding="utf-8")
    assert txt.startswith("WEBVTT\n")
    assert "00:00:01.500 --> 00:00:03.200" in txt


def test_sakura_and_deepseek_translator_protocols(tmp_path: Path):
    recorded: list[dict] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            recorded.append(body)
            msgs = body["messages"]
            last = msgs[-1]["content"]
            if msgs[0]["role"] == "system":
                obj = json.loads(last[last.find("{") :])
                reply = json.dumps(
                    {"translations": {k: f"译({k}):{v}" for k, v in obj.items()}},
                    ensure_ascii=False,
                )
            else:
                assert all(m["role"] != "system" for m in msgs)
                ja = last.split("翻译成中文：", 1)[1].split("\n")
                reply = "\n".join(f"樱:{x}" for x in ja)
            resp = {
                "choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 30,
                    "total_tokens": 130,
                    "prompt_cache_hit_tokens": 60,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            }
            raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    try:
        sample = tmp_path / "01_1. Demo...!.srt"
        sample.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nおはよう\n\n"
            "2\n00:00:02,500 --> 00:00:04,000\nいい天気だね\n\n"
            "3\n00:00:04,500 --> 00:00:06,000\nまた明日\n",
            encoding="utf-8",
        )

        # DeepSeek JSON mode (thinking disabled + full track context + VTT output)
        tr_ds = SubtitleTranslator(
            base_url=f"http://127.0.0.1:{port}/v1",
            model_name="deepseek-flash",
            api_key="sk-mock",
            prompt_mode="general_json",
            batch_size=2,
            context_size=1,
            enable_thinking=False,
            full_track_context=True,
        )
        out_ds = tr_ds.translate_file(sample, tmp_path / sample.stem, write_vtt=True)
        assert out_ds[0].name == "01_1. Demo...!.vtt"
        assert tr_ds.usage_stats["api_calls"] == 2
        assert tr_ds.usage_stats["cache_hit_tokens"] == 120
        assert recorded[0].get("thinking") == {"type": "disabled"}
        assert "おはよう" in recorded[0]["messages"][0]["content"]  # full-track prefix

        # Sakura v2 mode (no system prompt + multi-turn context)
        tr_sk = SubtitleTranslator(
            base_url=f"http://127.0.0.1:{port}/v1",
            model_name="sakura-14b",
            prompt_mode="sakura_v2",
            batch_size=2,
            context_size=1,
        )
        out_sk = tr_sk.translate_file(sample, tmp_path / "sakura_out", write_vtt=True)
        parsed = parse_subtitle_file(out_sk[0])
        assert [e.text for e in parsed] == ["樱:おはよう", "樱:いい天気だね", "樱:また明日"]
        assert recorded[-1]["messages"][1]["role"] == "assistant"
    finally:
        srv.shutdown()


def test_mlx_backend_raises_helpful_error_when_unavailable():
    backend = MlxWhisperBackend()
    with pytest.raises(RuntimeError, match="mlx-whisper"):
        backend.run(TranscribeRequest(inputs=[]), lambda _m, _l: None, threading.Event())


def test_prefix_cache_ordering_and_short_track_skip(tmp_path: Path):
    """Ensure shared work prefix stays byte-identical across tracks and 1-batch tracks skip duplicate full text."""
    # Create chapters.json with unsorted tag keys + chapters
    (tmp_path / "chapters.json").write_text(
        json.dumps(
            {
                "tags": {"title": "作品A", "album": "RJ999999", "artist": "CV测试"},
                "chapters": [
                    {"index": 1, "start_ms": 0, "end_ms": 60000, "title": "序章"},
                    {"index": 2, "start_ms": 60000, "end_ms": 180000, "title": "本篇"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    tr = SubtitleTranslator(
        base_url="https://api.deepseek.com/v1",
        model_name="deepseek-flash",
        api_key="sk-mock",
        glossary="先輩=学长",
        batch_size=5,
        full_track_context=True,
    )

    t1 = tmp_path / "01_short.srt"
    t2 = tmp_path / "02_long.srt"
    t1.write_text("1\n00:00:00,000 --> 00:00:02,000\nおはよう\n", encoding="utf-8")
    t2.write_text("1\n00:00:00,000 --> 00:00:02,000\nおやすみ\n", encoding="utf-8")

    # Simulate preparing Track 1 vs Track 2 prompts
    tr._work_metadata = tr._collect_work_metadata(t1)
    tr._current_track_label = f"当前音轨文件：{t1.name}"
    tr._full_track_text = "1: おはよう"
    p1 = tr._build_general_system_prompt()

    tr._work_metadata = tr._collect_work_metadata(t2)
    tr._current_track_label = f"当前音轨文件：{t2.name}"
    tr._full_track_text = "1: おやすみ"
    p2 = tr._build_general_system_prompt()

    # The entire shared prefix up to `当前音轨文件：` must be 100% byte-identical
    cut1 = p1.index("当前音轨文件：")
    cut2 = p2.index("当前音轨文件：")
    assert cut1 == cut2
    assert p1[:cut1] == p2[:cut2]
    assert "先輩=学长" in p1[:cut1]
    assert "章节目录" in p1[:cut1]
    assert '"album": "RJ999999", "artist": "CV测试", "title": "作品A"' in p1[:cut1]

    # Single-batch short track (total <= batch_size) should NOT duplicate full text into system prompt
    recorded: list[dict] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            recorded.append(body)
            resp = {
                "choices": [{"message": {"content": '{"translations": {"1": "早安"}}'}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 200,
                    "completion_tokens": 12,
                    "total_tokens": 212,
                    "prompt_cache_hit_tokens": 128,
                },
            }
            raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_address[1]
        logs: list[str] = []
        tr_short = SubtitleTranslator(
            base_url=f"http://127.0.0.1:{port}/v1",
            model_name="deepseek-flash",
            api_key="sk-mock",
            batch_size=5,
            full_track_context=True,
            log_cb=lambda m, _l="info": logs.append(m),
        )
        tr_short.translate_file(t1, tmp_path / "01_short_out", write_vtt=True)
        assert len(recorded) == 1
        sys_msg = recorded[0]["messages"][0]["content"]
        assert "本音轨完整日文原文" not in sys_msg
        assert any("缓存 64%" in ln for ln in logs)
    finally:
        srv.shutdown()
