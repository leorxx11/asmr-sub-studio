"""Tests for ChickenRice CLI stdout progress tracking."""

from asmr_sub_studio.core.transcriber import _ChickenRiceProgressTracker


def test_chickenrice_smart_vad_and_chunk_progress():
    tracker = _ChickenRiceProgressTracker(total_files=8)

    # Initial global VAD scan (1..9 / 10)
    r1 = tracker.feed("VAD进度: 5/10 块 (50.0%) 在 GPU (CUDA) 上")
    assert r1 is not None
    pct1, detail1, log1 = r1
    assert 0 < pct1 < 2.5
    assert "第 1/8 轨" in detail1 and "VAD 50%" in detail1
    assert log1 == ""  # noisy intermediate VAD suppressed

    # Glued final VAD + Smart VAD split plan on one CR line (real-world infer.exe output)
    r2 = tracker.feed("VAD进度: 10/10 块 (100.0%) 在 GPU (CUDA) 上Smart VAD split planned 12 chunk(s)")
    assert r2 is not None
    pct2, detail2, log2 = r2
    assert pct2 > pct1
    assert "分块 0/12" in detail2
    assert log2 and "12 块" in log2

    # Chunk-by-chunk progress ticks monotonically up inside Track 1
    prev_pct = pct2
    for chunk_idx in range(1, 13):
        rc = tracker.feed("VAD进度: 1/1 块 (100.0%) 在 GPU (CUDA) 上")
        assert rc is not None
        pct_c, detail_c, log_c = rc
        assert pct_c > prev_pct
        assert f"分块 {chunk_idx}/12" in detail_c
        assert log_c and f"{chunk_idx}/12" in log_c
        prev_pct = pct_c

    # Track 1 finishes writing .srt (and even if .vtt is also written for same stem, counts once)
    rw1 = tracker.feed(r"正在写入：C:\tmp\01_intro.srt")
    assert rw1 is not None
    assert round(rw1[0], 1) == 12.5
    assert rw1[1] == "已完成 1/8 轨"

    rw1_vtt = tracker.feed(r"正在写入：C:\tmp\01_intro.vtt")
    assert rw1_vtt is not None
    assert round(rw1_vtt[0], 1) == 12.5

    # Track 2 starts cleanly at track #2
    r_next = tracker.feed("VAD进度: 1/4 块 (25.0%) 在 GPU (CUDA) 上")
    assert r_next is not None
    assert r_next[0] > 12.5
    assert "第 2/8 轨" in r_next[1]
