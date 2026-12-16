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


def test_mlx_backend_placeholder_raises_helpful_error():
    backend = MlxWhisperBackend()
    with pytest.raises(NotImplementedError, match="mlx-whisper"):
        backend.run(TranscribeRequest(inputs=[]), lambda _m, _l: None, threading.Event())
