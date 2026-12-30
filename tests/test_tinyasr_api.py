"""TinyASR API tests. The end-to-end ones use the real engine and the local benchmark audio, and skip without them."""
import asyncio
import audioop
import base64
import contextlib
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from services.tinyasr_api import audio, engine  # noqa: E402

BENCH = ROOT / "reports" / "TINYASR_BENCHMARK"
needs_engine = pytest.mark.skipif(not (engine.HOME / "tinyasr.wasm").exists() or not (BENCH / "audio.f32").exists(),
                                  reason="TinyASR runtime or benchmark audio is not on this machine")


def clips(lang, count=3):
    rows = [json.loads(x) for x in (BENCH / "panel.jsonl").read_text(encoding="utf-8").splitlines()]
    saved = {r["uid"]: r["hyp"] for r in map(json.loads, (BENCH / f"file_{lang}.jsonl").read_text(encoding="utf-8").splitlines())}
    rows = [r for r in rows if r["lang"] == lang and r["condition"] == "original" and saved.get(r["uid"])][:count]
    with (BENCH / "audio.f32").open("rb") as f:
        for r in rows:
            f.seek(r["offset"])
            yield np.frombuffer(f.read(4 * r["n"]), "<f4"), saved[r["uid"]]


def wav(samples, rate=16000, subtype="FLOAT"):
    out = io.BytesIO()
    soundfile.write(out, samples, rate, format="WAV", subtype=subtype)
    return {"file": ("a.wav", out.getvalue())}


@contextlib.contextmanager
def api():  # not a fixture, so scripts/run_tests_nopytest.py can run this file too
    from fastapi.testclient import TestClient
    from services.tinyasr_api.app import app
    with TestClient(app) as c:
        yield c


def login(password):
    return {"Authorization": "Basic " + base64.b64encode(f"demo:{password}".encode()).decode()}


def receive_until_done(ws):
    events = []
    while not events or events[-1]["type"] not in ("done", "error"):
        events.append(ws.receive_json())
    return events


# --- no engine needed ---

def test_g711_matches_reference():
    codes = bytes(range(256))
    for name, decode in (("mulaw", audioop.ulaw2lin), ("alaw", audioop.alaw2lin)):
        expected = np.frombuffer(decode(codes, 2), "<i2") / 32768
        np.testing.assert_array_equal(audio.G711[name], expected.astype(np.float32))


@pytest.mark.parametrize("rate", [16000, 8000])
def test_stream_decoder_is_independent_of_packet_size(rate):
    x = (np.sin(np.arange(rate) / 7) * 9000).astype("<i2").tobytes()
    whole = audio.StreamDecoder("pcm_s16le", rate).push(x, last=True)
    d = audio.StreamDecoder("pcm_s16le", rate)
    parts = [d.push(x[i:i + 333]) for i in range(0, len(x), 333)] + [d.push(b"", last=True)]
    np.testing.assert_allclose(np.concatenate(parts), whole, atol=1e-6)
    assert abs(len(whole) - 16000) <= 1


def test_uncovered_speech():
    segments = [{"start": 1.0, "end": 5.0}, {"start": 8.0, "end": 8.5}, {"start": 10.0, "end": 12.0}]
    words = [{"start": 1.1, "end": 1.5}, {"start": 3.0, "end": 4.8}]
    assert audio.uncovered(segments, words) == [(1.5, 3.0), (10.0, 12.0)]
    assert audio.uncovered(segments, []) == [(1.0, 5.0), (10.0, 12.0)]


# --- real engine ---

@needs_engine
def test_routing():
    c = engine.Catalog()
    assert c.pack_for("hi") == ("hi-mr-ur", "hi")
    assert c.pack_for("EN") == ("en-ru-uk", "en")
    assert c.choices("en, HI") == (["en", "hi"], False)
    codes, automatic = c.choices("auto")
    assert automatic and {"en", "hi", "ta", "bn"} <= set(codes) and all(c.has(x) for x in codes)
    for bad in ("", "xx", "hi-en", "hindi", "en,xx", "hi,hi-Deva"):
        with pytest.raises(engine.BadLanguage):
            c.choices(bad)
    for info in c.packs.values():  # with everything installed, the choice of pack must not drift
        info["installed"] = True
    assert [c.pack_for(x)[0] for x in ("en", "bn", "fa", "km")] == ["en-ru-uk", "bn", "fa", "en-km"]
    missing = [x for x in engine.LID_KNOWN if not c.has(x)]
    assert sorted(missing) == ["ca", "ne", "other", "sw", "tl"]


@needs_engine
def test_detector_labels_match_the_model():
    async def run():
        worker = await engine.Worker.start("tinylid")
        assert worker.languages == engine.LID_LABELS
        worker.kill()
        await worker.process.wait()
    asyncio.run(run())


@needs_engine
def test_detects_language_and_marks_confidence():
    with api() as client:
        for lang in ("en", "hi"):
            right = []  # detection is not perfect, so ask for most of six clips and then check one of those in detail
            for samples, expected in clips(lang, 6):
                r = client.post("/v1/transcribe", files=wav(samples),
                                data={"language": "en,hi", "confidence": "true"}).json()
                if r["language"] == lang:
                    right.append((len(samples), samples, expected, r))
            assert len(right) >= 4
            _, samples, expected, r = max(right, key=lambda x: x[0])
            assert r["text"] == expected and r["detection"]["probability"] > 0.5
            assert {w["confidence"] for w in r["words"]} <= {"high", "low"}
            with client.websocket_connect("/v1/stream?language=en,hi") as ws:
                assert ws.receive_json()["type"] == "ready"
                raw = (samples * 32767).astype("<i2").tobytes()
                for i in range(0, len(raw), 6400):
                    ws.send_bytes(raw[i:i + 6400])
                ws.send_json({"type": "finish"})
                events = receive_until_done(ws)
            assert [e["language"] for e in events if e["type"] == "language"] == [lang]
            assert events[-1]["type"] == "done" and events[-1]["text"] and events[-1]["language"] == lang
        quiet = np.zeros(32000, np.float32)
        r = client.post("/v1/transcribe", files=wav(quiet)).json()  # auto is the default
        assert r["text"] == "" and r["language"] is None
        with client.websocket_connect("/v1/stream") as ws:
            ws.receive_json()
            ws.send_bytes(quiet.astype("<i2").tobytes())
            ws.send_json({"type": "finish"})
            assert receive_until_done(ws)[-1]["language"] is None


@needs_engine
def test_pack_that_is_not_on_disk_is_fetched_into_memory(tmp_path):
    for name in ("meta.json", "tinyasr.wasm", "silero_vad.onnx.gz"):
        (tmp_path / name).write_bytes((engine.HOME / name).read_bytes())

    async def run():
        samples, expected = next(clips("en"))
        pool, old, engine.BASE = engine.Pool(2, tmp_path), engine.BASE, engine.HOME.as_uri() + "/"
        try:
            async with pool.job("en-ru-uk", mode="file", languages="en", beam=4) as worker:
                words = (await worker.audio(samples))["words"] + (await worker.command(op="finish"))["words"]
            assert " ".join(w["text"] for w in words) == expected
            assert list(pool.fetched) == ["en-ru-uk"] and not (tmp_path / "en-ru-uk.tzf.gz").exists()
            engine.BASE = (tmp_path / "missing").as_uri() + "/"
            with pytest.raises(engine.EngineError, match="could not fetch"):
                async with pool.job("hi-mr-ur", mode="file", languages="hi", beam=4):
                    pass
            assert pool.active == 0
        finally:
            engine.BASE = old
            await pool.close()
    asyncio.run(run())


def test_downloader_verifies_and_keeps_space(tmp_path):
    from services.tinyasr_api import download
    source, home = tmp_path / "source", tmp_path / "home"
    source.mkdir(), home.mkdir()
    (source / "a.gz").write_bytes(b"good")
    old, download.BASE = download.BASE, source.as_uri() + "/"
    try:
        download.fetch(home, "a.gz", hashlib.sha256(b"good").hexdigest())
        assert (home / "a.gz").read_bytes() == b"good"
        (home / "a.gz").unlink()
        with pytest.raises(RuntimeError):
            download.fetch(home, "a.gz", "0" * 64)
        assert list(home.iterdir()) == []
    finally:
        download.BASE = old


@needs_engine
@pytest.mark.parametrize("lang", ["en", "hi"])
def test_file_matches_benchmark(lang):
    with api() as client:
        for samples, expected in clips(lang):
            r = client.post("/v1/transcribe", files=wav(samples), data={"language": lang})
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["text"] == expected
            assert body["language"] == lang and body["words"][0]["end"] > body["words"][0]["start"]


@needs_engine
@pytest.mark.parametrize("encoding", ["pcm_s16le", "mulaw"])
def test_stream(encoding):
    with api() as client:
        samples, _ = next(clips("en"))
        rate, x = 16000, samples
        if encoding == "mulaw":
            import soxr
            rate, x = 8000, soxr.resample(samples, 16000, 8000)
        raw = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
        if encoding == "mulaw":
            raw = audioop.lin2ulaw(raw, 2)
        step = rate * audio.ENCODINGS[encoding] // 50
        with client.websocket_connect(f"/v1/stream?language=en&encoding={encoding}&sample_rate={rate}") as ws:
            assert ws.receive_json()["type"] == "ready"
            for i in range(0, len(raw), step):
                ws.send_bytes(raw[i:i + step])
            ws.send_json({"type": "finish"})
            events = receive_until_done(ws)
        kinds = [e["type"] for e in events]
        assert "speech_start" in kinds and "speech_end" in kinds and "final" in kinds
        assert events[-1]["type"] == "done" and events[-1]["text"]
        assert events[-1]["duration"] == pytest.approx(len(samples) / 16000, abs=0.01)


@needs_engine
def test_silence_gives_no_text():
    with api() as client:
        quiet = wav(np.zeros(32000, np.float32))
        assert client.post("/v1/transcribe", files=quiet, data={"language": "en"}).json()["text"] == ""
        assert client.post("/v1/vad", files=quiet).json()["segments"] == []


@needs_engine
def test_vad_finds_speech_between_silence():
    with api() as client:
        samples, _ = next(clips("en"))
        pad = np.zeros(32000, np.float32)
        segments = client.post("/v1/vad", files=wav(np.concatenate([pad, samples, pad]))).json()["segments"]
        assert segments and segments[0]["start"] >= 1.8
        assert segments[-1]["end"] <= 2 + len(samples) / 16000 + 0.6


@needs_engine
def test_large_upload_and_bad_input():
    with api() as client:
        assert client.get("/").url.path == "/docs"
        big = wav(np.zeros(16000 * 60, np.float32))  # 3.8 MB: must not spill to the temp drive
        assert client.post("/v1/vad", files=big).status_code == 200
        ok = wav(np.zeros(1600, np.float32))
        assert client.post("/v1/transcribe", files=ok, data={"language": "hindi"}).status_code == 422
        assert client.post("/v1/transcribe", files=ok, data={"language": "xx"}).status_code == 422
        assert client.post("/v1/transcribe", files=ok, data={"language": "en", "beam": 99}).status_code == 422
        assert client.post("/v1/transcribe", files={"file": ("a.wav", b"junk")}, data={"language": "en"}).status_code == 415
        for query, send in (("language=xx", None), ("language=en&encoding=opus", None), ("language=en", "hello")):
            with client.websocket_connect(f"/v1/stream?{query}") as ws:
                if send:
                    assert ws.receive_json()["type"] == "ready"
                    ws.send_text(send)
                assert ws.receive_json()["code"] == "bad_request"


@needs_engine
def test_password_protects_every_path():
    from starlette.websockets import WebSocketDisconnect
    os.environ["TINYASR_PASSWORD"] = "p\u00e4ss"
    try:
        with api() as client:
            for path in ("/health", "/docs", "/openapi.json", "/v1/models"):
                assert client.get(path).status_code == 401
                assert client.get(path, auth=("demo", "wrong")).status_code == 401
                assert client.get(path, headers=login("p\u00e4ss")).status_code == 200
            assert client.post("/v1/vad", files=wav(np.zeros(1600, np.float32))).status_code == 401
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect("/v1/stream?language=en"):
                    pass
            with client.websocket_connect("/v1/stream?language=en", headers=login("p\u00e4ss")) as ws:
                assert ws.receive_json()["type"] == "ready"
    finally:
        del os.environ["TINYASR_PASSWORD"]


@needs_engine
def test_pool_limit_reuse_and_recovery():
    async def run():
        pool = engine.Pool(limit=1)
        options = dict(mode="file", languages="en", beam=4)
        async with pool.job("en-ru-uk", **options) as first:
            with pytest.raises(engine.Busy):
                async with pool.job("en-ru-uk", **options):
                    pass
        async with pool.job("en-ru-uk", **options) as second:
            assert second is first
        with pytest.raises(engine.EngineError):
            async with pool.job("en-ru-uk", **options) as worker:
                worker.kill()
                await worker.command(op="finish")
        async with pool.job("hi-mr-ur", mode="file", languages="hi", beam=4) as fresh:  # slot freed, other pack
            assert fresh is not first
            assert (await fresh.command(op="finish"))["words"] == []
        assert pool.active == 0
        await pool.close()
    asyncio.run(run())
