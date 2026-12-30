"""TinyASR over HTTP and WebSocket. See README.md; run with `python -m services.tinyasr_api`."""
import asyncio
import base64
import contextlib
import difflib
import json
import os
import secrets
import time
import unicodedata
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from starlette.formparsers import MultiPartParser
from starlette.responses import RedirectResponse, Response

from . import audio, engine

MAX_UPLOAD = int(os.environ.get("TINYASR_MAX_UPLOAD_MB", "100")) * 1024 * 1024
IDLE_SECONDS = 30.0
FILE_CHUNK = 10 * audio.RATE
QUEUE_PACKETS = 256
MAX_PACKET = 1024 * 1024
# Keep uploads in memory: customer audio is never written to disk, and a full temp drive cannot break requests.
MultiPartParser.spool_max_size = MAX_UPLOAD + 1024 * 1024

NOT_AVAILABLE = {
    "noise_cancellation": "needs a noise-cleaning model",
    "caller_selection": "needs a speaker-recognition model",
    "voice_activity_projection": "needs the agent's audio on a second channel, and a model for each language",
}


@contextlib.asynccontextmanager
async def lifespan(app):
    app.state.catalog = engine.Catalog()
    app.state.vad = audio.VadModel(engine.HOME / "silero_vad.onnx.gz")
    app.state.pool = engine.Pool()
    yield
    await app.state.pool.close()


class Password:
    """HTTP Basic login on every path, WebSocket included, when TINYASR_PASSWORD is set. Browsers prompt for it."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        password = os.environ.get("TINYASR_PASSWORD")
        if password and scope["type"] in ("http", "websocket"):
            expected = b"Basic " + base64.b64encode(f"demo:{password}".encode())
            if not secrets.compare_digest(dict(scope["headers"]).get(b"authorization", b""), expected):
                if scope["type"] == "websocket":
                    await receive()
                    return await send({"type": "websocket.close", "code": 1008})
                return await Response("login required", 401, {"WWW-Authenticate": 'Basic realm="TinyASR"'})(
                    scope, receive, send)
        await self.app(scope, receive, send)


app = FastAPI(title="TinyASR API", version="1.0.0", lifespan=lifespan)
app.add_middleware(Password)


def join(words):
    text = ""
    for w in words:
        if text and not w.get("join") and not w["text"].startswith("\n"):
            text += " "
        text += w["text"]
    return text


def mark_confidence(words, second):
    """A word is 'high' when a second, greedy decode also wrote it. On 324 local clips high words were right 83-92% of
    the time and low words 34-53% (en, hi, Hinglish); other languages were not measured."""
    def plain(items):
        return ["".join(c for c in unicodedata.normalize("NFC", w["text"]).lower() if unicodedata.category(c)[0] != "P")
                for w in items]
    agreed = set()
    for block in difflib.SequenceMatcher(None, plain(words), plain(second), autojunk=False).get_matching_blocks():
        agreed.update(range(block.a, block.a + block.size))
    return [{**w, "confidence": "high" if i in agreed else "low"} for i, w in enumerate(words)]


async def fill_gaps(worker, samples, words, segments, options):
    """In loud noise the engine's beam search often prefers to write nothing. Read those stretches again greedily, which
    recovers most of them but can also invent words from noise, so every such word is marked uncertain."""
    found = []
    for start, end in audio.uncovered(segments, words):
        offset = max(0, int((start - 0.2) * audio.RATE))
        await worker.command(op="open", beam=1, **options)
        piece = samples[offset:int((end + 0.2) * audio.RATE)]
        extra = (await worker.audio(piece))["words"] + (await worker.command(op="finish"))["words"]
        shift = offset / audio.RATE
        found += [{**w, "start": round(w["start"] + shift, 3), "end": round(w["end"] + shift, 3), "uncertain": True}
                  for w in extra]
    return sorted(words + found, key=lambda w: w["start"]) if found else words


async def read_upload(request, upload):
    if int(request.headers.get("content-length") or 0) > MAX_UPLOAD + 1024 * 1024:
        raise HTTPException(413, "file too large")
    data = await upload.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "file too large")
    try:
        samples = await asyncio.to_thread(audio.decode_file, data)
    except audio.BadAudio as error:
        raise HTTPException(415, str(error)) from None
    if not len(samples):
        raise HTTPException(400, "the audio is empty")
    return audio.raise_quiet(samples)


@app.get("/", include_in_schema=False)
async def home():
    return RedirectResponse("/docs")


@app.get("/health")
async def health():
    pool = app.state.pool
    return {"status": "ok", "slots": pool.limit, "active": pool.active}


@app.get("/v1/models")
async def models():
    catalog = app.state.catalog
    every = sorted({c for p in catalog.packs.values() for c in p["languages"]})
    return {"languages": [c for c in every if catalog.has(c)],
            "detectable": [c for c in every if catalog.has(c) and c in engine.LID_KNOWN], "packs": catalog.packs, "not_available": NOT_AVAILABLE}


@app.post("/v1/transcribe")
async def transcribe(
    request: Request,
    file: Annotated[UploadFile, File()],
    language: Annotated[str, Form(description="auto, a shortlist such as en,hi, or one code such as hi. "
                                  "One code is the most accurate, auto the least.")] = "auto",
    beam: Annotated[int, Form(ge=1, le=8)] = 4,
    key_terms: Annotated[str, Form(max_length=2000)] = "",
    confidence: Annotated[bool, Form(description="Mark each word high or low. Takes about twice as long.")] = False,
):
    try:
        codes, automatic = app.state.catalog.choices(language)
    except engine.BadLanguage as error:
        raise HTTPException(422, str(error)) from None
    samples = await read_upload(request, file)
    started, pool = time.perf_counter(), app.state.pool

    async def read(worker):
        words = []
        for i in range(0, len(samples), FILE_CHUNK):
            if await request.is_disconnected():
                raise HTTPException(499, "client disconnected")
            words += (await worker.audio(samples[i:i + FILE_CHUNK]))["words"]
        return words + (await worker.command(op="finish"))["words"]

    detection, code, pack, words = None, codes[0], None, []
    try:
        if len(codes) > 1:
            speech = await asyncio.to_thread(audio.first_speech, app.state.vad, samples)
            detection = await pool.detect(speech, codes, automatic) if len(speech) else None
            code = detection and detection["language"]
        if code:
            pack, code = app.state.catalog.pack_for(code)
            options = dict(mode="file", languages=code, key_terms=key_terms)
            async with pool.job(pack, beam=beam, **options) as worker:
                words = await read(worker)
                if confidence and words:
                    await worker.command(op="open", beam=1, **options)
                    words = mark_confidence(words, await read(worker))
                segments = await asyncio.to_thread(audio.speech_segments, app.state.vad, samples)
                words = await fill_gaps(worker, samples, words, segments, options)
                if confidence:
                    words = [{"confidence": "low", **w} for w in words]
    except engine.Busy as error:
        raise HTTPException(503, str(error), headers={"Retry-After": "2"}) from None
    except engine.EngineError as error:
        raise HTTPException(502, str(error)) from None
    return {
        "text": join(words), "language": code, "detection": detection,
        "uncertain": any(w.get("uncertain") for w in words), "words": words, "pack": pack,
        "duration": round(len(samples) / audio.RATE, 3),
        "processing_seconds": round(time.perf_counter() - started, 3),
    }


@app.post("/v1/vad")
async def vad(request: Request, file: Annotated[UploadFile, File()]):
    samples = await read_upload(request, file)
    segments = await asyncio.to_thread(audio.speech_segments, app.state.vad, samples)
    return {"segments": segments, "duration": round(len(samples) / audio.RATE, 3)}


class Transcript:
    """Turns engine events into the public ones and keeps the committed words."""

    def __init__(self):
        self.words, self.partial = [], ""

    def convert(self, events):
        for e in events:
            kind = e["type"]
            if kind in ("commit", "replace"):
                if kind == "replace":
                    self.words = []
                self.words += e["words"]
                self.partial = ""
                yield {"type": "final", "text": join(e["words"]), "words": e["words"]}
            elif kind == "partial":
                text = join(e["open"] + e["tail"])
                if text != self.partial:
                    self.partial = text
                    yield {"type": "partial", "text": text}
            elif kind == "eou":
                yield {"type": "turn", "at": e["at"], "probability": e["p"], "finished": e["p"] > 0.5}
            elif kind == "language":
                yield {"type": "language", "language": e["lang"]}


@app.websocket("/v1/stream")
async def stream(ws: WebSocket):
    await ws.accept()
    lock = asyncio.Lock()

    async def send(message):
        async with lock:  # voice events and text come from two tasks
            await ws.send_json(message)

    async def fail(code, reason, message):
        with contextlib.suppress(WebSocketDisconnect, RuntimeError):
            await send({"type": "error", "code": reason, "message": message})
            await ws.close(code)

    q = ws.query_params
    try:
        codes, automatic = app.state.catalog.choices(q.get("language", "auto"))
        encoding, rate, beam = q.get("encoding", "pcm_s16le"), int(q.get("sample_rate", 16000)), int(q.get("beam", 4))
        if encoding not in audio.ENCODINGS:
            raise ValueError(f"encoding must be one of {', '.join(audio.ENCODINGS)}")
        if not 8000 <= rate <= 48000:
            raise ValueError("sample_rate must be 8000 to 48000")
        if not 1 <= beam <= 8:
            raise ValueError("beam must be 1 to 8")
    except ValueError as error:
        return await fail(1008, "bad_request", str(error))

    options = dict(mode="live", beam=beam,
                   low_cpu=q.get("low_cpu", "").lower() in ("1", "true"), key_terms=q.get("key_terms", "")[:2000])
    pool = app.state.pool
    decoder, vad = audio.StreamDecoder(encoding, rate), audio.Vad(app.state.vad)
    queue, transcript, total = asyncio.Queue(QUEUE_PACKETS), Transcript(), 0

    def job(code):
        pack, code = app.state.catalog.pack_for(code)
        return pool.job(pack, languages=code, **options)

    async def choose():
        """Hold the audio until the language is clear: at once if very sure, after 3 s of speech at the latest."""
        held, checks = [], [(1, 0.85), (2, 0.75), (3, 0.0)]
        while True:
            samples = await queue.get()
            if samples is not None:
                held.append(samples)
            seconds = len(vad.voiced) * vad.FRAME / audio.RATE
            if samples is None or seconds >= checks[0][0]:
                if not seconds:
                    return None, held, True
                found = await pool.detect(vad.speech(), codes, automatic)
                while checks and seconds >= checks[0][0]:
                    needed = checks.pop(0)[1]
                    if found["probability"] >= needed:
                        checks = []
                if samples is None or not checks:
                    await send({"type": "language", **found})
                    return found["language"], held, samples is None

    async def recognize(worker, held=(), ended=False):
        async def write(samples):
            for event in transcript.convert((await worker.audio(samples))["events"]):
                await send(event)
        for samples in held:
            await write(samples)
        while not ended and (samples := await queue.get()) is not None:
            await write(samples)
        result = await worker.command(op="finish")
        for event in transcript.convert(result["events"]):
            await send(event)

    async def done(code):
        await send({"type": "done", "text": join(transcript.words), "words": transcript.words,
                    "language": code, "duration": round(total / audio.RATE, 3)})

    async def fixed(worker):
        await recognize(worker)
        await done(codes[0])

    async def detected():
        code, held, ended = await choose()
        if code:
            async with job(code) as worker:
                await recognize(worker, held, ended)
        await done(code)

    async def receive():
        """Runs ahead of the recognizer, so speech_start is not held up by decoding."""
        nonlocal total
        while True:
            message = await asyncio.wait_for(ws.receive(), IDLE_SECONDS)
            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(message.get("code", 1005))
            data = message.get("bytes")
            last = data is None
            if last:
                try:
                    finished = json.loads(message["text"])["type"] == "finish"
                except (ValueError, KeyError, TypeError):
                    finished = False
                if not finished:
                    raise ValueError('text messages must be {"type": "finish"}')
                data = b""
            if len(data) > MAX_PACKET:
                raise ValueError("audio packets must be 1 MB or smaller")
            samples = decoder.push(data, last=last)
            total += len(samples)
            for event in vad.push(samples) + (vad.finish() if last else []):
                await send(event)
            if len(samples):
                await queue.put(samples)
            if last:
                return await queue.put(None)

    async def run(recognizer):
        await send({"type": "ready", "languages": ["auto"] if automatic else codes})
        tasks = [asyncio.create_task(receive()), asyncio.create_task(recognizer)]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    try:
        if len(codes) == 1:
            async with job(codes[0]) as worker:
                await run(fixed(worker))
        elif pool.active >= pool.limit:
            raise engine.Busy(f"all {pool.limit} engine slots are in use")
        else:
            await run(detected())
        await ws.close()
    except WebSocketDisconnect:
        pass
    except engine.Busy as error:
        await fail(1013, "busy", str(error))
    except engine.EngineError as error:
        await fail(1011, "engine_error", str(error))
    except asyncio.TimeoutError:
        await fail(1008, "idle", f"no audio for {IDLE_SECONDS:.0f} seconds")
    except ValueError as error:
        await fail(1008, "bad_request", str(error))
