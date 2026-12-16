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
