"""FastAPI endpoint and secret-masking privacy tests."""

from pathlib import Path

from fastapi.testclient import TestClient

from asmr_sub_studio.app import create_app


def test_settings_api_never_leaks_plaintext_secret(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("ASMR_STUDIO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    client = TestClient(create_app())

    # Initially unconfigured
    r0 = client.get("/api/settings")
    assert r0.status_code == 200
    assert r0.json()["settings"]["api_key_configured"] is False
    assert "translate_api_key" not in r0.json()["settings"]

    # Save a secret key
    secret = "sk-super-secret-value-987654321"
    r1 = client.put(
        "/api/settings",
        json={"settings": {"translate_batch_size": 12}, "new_api_key": secret},
    )
    assert r1.status_code == 200
    body_text = r1.text
    assert secret not in body_text
    assert r1.json()["settings"]["api_key_configured"] is True
    assert r1.json()["settings"]["api_key_masked"].startswith("sk-s")
    assert r1.json()["settings"]["api_key_masked"].endswith("4321")

    # Subsequent GET still never exposes plaintext
    r2 = client.get("/api/settings")
    assert secret not in r2.text
    assert r2.json()["settings"]["translate_batch_size"] == 12

    # Clearing secret works
    r3 = client.put("/api/settings", json={"settings": {}, "clear_api_key": True})
    assert r3.status_code == 200
    assert r3.json()["settings"]["api_key_configured"] is False


def test_parse_chapters_and_fs_list_endpoints(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("ASMR_STUDIO_DATA_DIR", str(tmp_path / "data"))
    client = TestClient(create_app())

    # Health & SPA index
    assert client.get("/api/health").json()["status"] == "ok"
    assert "ASMR Sub Studio" in client.get("/").text

    # Chapter parse
    r = client.post(
        "/api/chapters/parse",
        json={"text": "[00:00:00](https://example.com)\n[Track 1](https://example.com)\n[00:03:00](https://example.com)\n[Track 2](https://example.com)"},
    )
    assert r.status_code == 200
    assert len(r.json()["chapters"]) == 2

    # Local filesystem list (directory + file parent fallback + shortcuts)
    (tmp_path / "demo.m4a").write_bytes(b"123")
    r_fs = client.get("/api/fs/list", params={"path": str(tmp_path)})
    assert r_fs.status_code == 200
    body = r_fs.json()
    names = [e["name"] for e in body["entries"]]
    assert "demo.m4a" in names
    assert isinstance(body["shortcuts"], list)

    r_fs_file = client.get("/api/fs/list", params={"path": str(tmp_path / "demo.m4a")})
    assert r_fs_file.status_code == 200
    assert r_fs_file.json()["current"] == str(tmp_path)


def test_subtitle_preview_and_companion_audio(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("ASMR_STUDIO_DATA_DIR", str(tmp_path / "data"))
    client = TestClient(create_app())

    vtt = tmp_path / "01_intro.vtt"
    vtt.write_text("WEBVTT\n\n00:00:01.000 --> 00:00:03.500\n你好，欢迎回来。\n", encoding="utf-8")
    audio = tmp_path / "01_intro.m4a"
    audio.write_bytes(b"fake-m4a-data")

    r = client.get("/api/preview/subtitle", params={"path": str(vtt)})
    assert r.status_code == 200
    data = r.json()
    assert data["cue_count"] == 1
    assert data["cues"][0]["text"] == "你好，欢迎回来。"
    assert data["companion_audio"] == str(audio)

    r_media = client.get("/api/preview/media", params={"path": str(audio)})
    assert r_media.status_code == 200
    assert r_media.content == b"fake-m4a-data"

    # Rejects unsupported extensions
    secret = tmp_path / "notes.env"
    secret.write_text("SECRET=1", encoding="utf-8")
    assert client.get("/api/preview/media", params={"path": str(secret)}).status_code == 400
    assert client.get("/api/preview/subtitle", params={"path": str(secret)}).status_code == 400


def test_task_manager_fifo_queue_and_cancel_queued():
    import threading
    import time

    from asmr_sub_studio.tasks import TaskManager

    tm = TaskManager()
    gate = threading.Event()
    started = threading.Event()
    order: list[str] = []

    def work1(_rec):
        order.append("t1")
        started.set()
        gate.wait(timeout=3.0)
        return {}

    def work2(_rec):
        order.append("t2")
        return {}

    def work3(_rec):
        order.append("t3")
        return {}

    t1 = tm.start("pipeline", "Work 1", work1)
    assert started.wait(timeout=2.0)
    t2 = tm.start("pipeline", "Work 2", work2)
    t3 = tm.start("pipeline", "Work 3", work3)

    assert tm.get(t2.task_id).status == "queued"
    assert tm.get(t3.task_id).status == "queued"
    assert tm.queue_position(t2.task_id) == 1
    assert tm.queue_position(t3.task_id) == 2

    # Cancel t2 while queued
    assert tm.cancel(t2.task_id) is True
    assert tm.get(t2.task_id).status == "cancelled"
    assert tm.queue_position(t3.task_id) == 1

    # Release t1 -> t3 runs next, t2 is skipped
    gate.set()
    deadline = time.time() + 3.0
    while time.time() < deadline:
        if tm.get(t3.task_id).status == "completed":
            break
        time.sleep(0.02)

    assert tm.get(t1.task_id).status == "completed"
    assert tm.get(t2.task_id).status == "cancelled"
    assert tm.get(t3.task_id).status == "completed"
    assert order == ["t1", "t3"]


def test_batch_probe_and_cancel_queued_endpoint(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("ASMR_STUDIO_DATA_DIR", str(tmp_path / "data"))
    client = TestClient(create_app())

    f1 = tmp_path / "RJ01000001.m4a"
    f2 = tmp_path / "RJ01000002.mp3"
    f1.write_bytes(b"fake1")
    f2.write_bytes(b"fake2")

    r = client.post("/api/chapters/probe-batch", json={"paths": [str(tmp_path)]})
    assert r.status_code == 200
    items = r.json()["items"]
    assert len(items) == 2
    assert {it["name"] for it in items} == {"RJ01000001.m4a", "RJ01000002.mp3"}
    assert all("RJ0100000" in it["suggested_output_dir"] for it in items)

    r_cancel = client.post("/api/tasks/cancel-queued")
    assert r_cancel.status_code == 200
    assert r_cancel.json()["cancelled_count"] == 0


def test_batch_pipeline_cloud_api_async_overlap_and_clean_title(monkeypatch, tmp_path: Path):
    """Verify Cloud API mode overlaps transcription (GPU) and translation (API) across tracks."""
    import threading
    import time

    from asmr_sub_studio import app as app_mod

    monkeypatch.setenv("ASMR_STUDIO_DATA_DIR", str(tmp_path / "data"))
    fake_ffmpeg = tmp_path / "ffmpeg.exe"
    fake_ffmpeg.write_bytes(b"exe")
    monkeypatch.setenv("FFMPEG_PATH", str(fake_ffmpeg))

    w1 = tmp_path / "RJ100001.m4a"
    w2 = tmp_path / "RJ100002.m4a"
    w1.write_bytes(b"audio1")
    w2.write_bytes(b"audio2")

    # Mock FFmpeg split to create 1 audio file + chapters.json per work
    def fake_split(media_path, chapters, out_dir, **_kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        out_audio = out_dir / f"01_{media_path.stem}.m4a"
        out_audio.write_bytes(b"track")
        manifest = out_dir / "chapters.json"
        manifest.write_text('{"chapters": []}', encoding="utf-8")
        return [out_audio], manifest

    monkeypatch.setattr(app_mod, "split_media_by_chapters", fake_split)

    track1_translated = threading.Event()
    transcriber_calls: list[list[Path]] = []

    class FakeOverlapBackend:
        def run(self, req, log_cb, stop_event, progress_cb=None, file_done_cb=None):
            transcriber_calls.append(list(req.inputs))
            # Emit track 1 immediately
            srt1 = req.inputs[0] / "01_RJ100001.srt"
            srt1.write_text("1\n00:00:00,000 --> 00:00:02,000\nおはよう\n", encoding="utf-8")
            if file_done_cb:
                file_done_cb(srt1)
            # Wait here until background DeepSeek thread translates track 1 BEFORE track 2 finishes!
            assert track1_translated.wait(timeout=4.0), "Async translation did not overlap with transcription!"
            srt2 = req.inputs[1] / "01_RJ100002.srt"
            srt2.write_text("1\n00:00:00,000 --> 00:00:02,000\nおやすみ\n", encoding="utf-8")
            if file_done_cb:
                file_done_cb(srt2)
            return [srt1, srt2]

    monkeypatch.setattr(app_mod, "get_transcriber_backend", lambda _name: FakeOverlapBackend())

    class FakeTranslator:
        def __init__(self, **kwargs):
            self.usage_stats = {"api_calls": 2, "prompt_tokens": 100, "cache_hit_tokens": 80, "completion_tokens": 20, "reasoning_tokens": 0, "total_tokens": 120}

        def translate_file(self, input_path, output_base, **_kwargs):
            vtt = Path(f"{output_base}.vtt")
            vtt.write_text("WEBVTT\n\n00:00:00.000 --> 00:00:02.000\n译文\n", encoding="utf-8")
            if "RJ100001" in input_path.name:
                track1_translated.set()
            return [vtt]

        def format_usage_summary(self):
            return " (mock usage)"

    monkeypatch.setattr(app_mod, "SubtitleTranslator", FakeTranslator)

    client = TestClient(create_app())
    r = client.post(
        "/api/pipeline/batch",
        json={
            "mode": "pipeline",
            "translate_engine": "deepseek",
            "new_api_key": "sk-test-key",
            "items": [
                {
                    "source_path": str(w1),
                    "output_dir": str(tmp_path / "out" / "RJ100001"),
                    "chapters": [{"index": 1, "start_ms": 0, "end_ms": 2000, "title": "t1"}],
                },
                {
                    "source_path": str(w2),
                    "output_dir": str(tmp_path / "out" / "RJ100002"),
                    "chapters": [{"index": 1, "start_ms": 0, "end_ms": 2000, "title": "t2"}],
                },
            ],
        },
    )
    assert r.status_code == 200
    tid = r.json()["task_ids"][0]

    deadline = time.time() + 5.0
    snap = {}
    while time.time() < deadline:
        snap = client.get(f"/api/tasks/{tid}").json()
        if snap["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert snap["status"] == "completed", snap
    assert "一条龙" not in snap["title"]
    assert "RJ100001 等 2 部作品" == snap["title"]
    assert len(transcriber_calls) == 1  # Whisper loaded ONCE for both works!
    assert len(snap["outputs"]) == 2
    # Intermediate .srt cleaned up after .vtt written
    assert not (tmp_path / "out" / "RJ100001" / "01_RJ100001.srt").exists()
    assert (tmp_path / "out" / "RJ100001" / "01_RJ100001.vtt").exists()
    assert (tmp_path / "out" / "RJ100002" / "01_RJ100002.vtt").exists()


def test_batch_pipeline_local_sakura_runs_strictly_staged(monkeypatch, tmp_path: Path):
    """Verify local Sakura waits until ALL works finish transcription, then starts llama-server ONCE."""
    import time

    from asmr_sub_studio import app as app_mod

    monkeypatch.setenv("ASMR_STUDIO_DATA_DIR", str(tmp_path / "data"))
    fake_ffmpeg = tmp_path / "ffmpeg.exe"
    fake_ffmpeg.write_bytes(b"exe")
    monkeypatch.setenv("FFMPEG_PATH", str(fake_ffmpeg))

    w1 = tmp_path / "RJ200001.m4a"
    w2 = tmp_path / "RJ200002.m4a"
    w1.write_bytes(b"audio1")
    w2.write_bytes(b"audio2")

    events: list[str] = []

    def fake_split(media_path, chapters, out_dir, **_kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        out_audio = out_dir / f"01_{media_path.stem}.m4a"
        out_audio.write_bytes(b"track")
        manifest = out_dir / "chapters.json"
        manifest.write_text('{"chapters": []}', encoding="utf-8")
        events.append(f"split:{media_path.stem}")
        return [out_audio], manifest

    monkeypatch.setattr(app_mod, "split_media_by_chapters", fake_split)

    class FakeBackend:
        def run(self, req, log_cb, stop_event, progress_cb=None, file_done_cb=None):
            events.append("transcribe_start")
            out = []
            for d in req.inputs:
                srt = d / f"01_{d.name}.srt"
                srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nテスト\n", encoding="utf-8")
                out.append(srt)
            events.append("transcribe_end")
            return out

    monkeypatch.setattr(app_mod, "get_transcriber_backend", lambda _name: FakeBackend())

    class FakeLlama:
        def __init__(self):
            self.port = 8080
            self.process = None

        @property
        def base_url(self):
            return "http://127.0.0.1:8080/v1"

        def ensure_started(self, **_kwargs):
            events.append("llama_start")
            return True

        def stop(self):
            events.append("llama_stop")

    monkeypatch.setattr(app_mod, "LlamaServerManager", FakeLlama)

    class FakeTranslator:
        def __init__(self, **kwargs):
            self.usage_stats = {}

        def translate_file(self, input_path, output_base, **_kwargs):
            events.append(f"translate:{input_path.stem}")
            vtt = Path(f"{output_base}.vtt")
            vtt.write_text("WEBVTT\n\n00:00:00.000 --> 00:00:02.000\n测试\n", encoding="utf-8")
            return [vtt]

        def format_usage_summary(self):
            return ""

    monkeypatch.setattr(app_mod, "SubtitleTranslator", FakeTranslator)

    client = TestClient(create_app())
    r = client.post(
        "/api/pipeline/batch",
        json={
            "mode": "pipeline",
            "translate_engine": "sakura_local",
            "items": [
                {
                    "source_path": str(w1),
                    "output_dir": str(tmp_path / "out" / "RJ200001"),
                    "chapters": [{"index": 1, "start_ms": 0, "end_ms": 2000, "title": "t1"}],
                },
                {
                    "source_path": str(w2),
                    "output_dir": str(tmp_path / "out" / "RJ200002"),
                    "chapters": [{"index": 1, "start_ms": 0, "end_ms": 2000, "title": "t2"}],
                },
            ],
        },
    )
    assert r.status_code == 200
    tid = r.json()["task_ids"][0]

    deadline = time.time() + 5.0
    snap = {}
    while time.time() < deadline:
        snap = client.get(f"/api/tasks/{tid}").json()
        if snap["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert snap["status"] == "completed", snap
    assert events == [
        "split:RJ200001",
        "split:RJ200002",
        "transcribe_start",
        "transcribe_end",
        "llama_start",
        "translate:01_RJ200001",
        "translate:01_RJ200002",
        "llama_stop",
    ]
