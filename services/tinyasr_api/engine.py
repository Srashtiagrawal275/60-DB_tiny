"""Pack discovery, language routing and the pool of engine processes."""
import asyncio
import contextlib
import hashlib
import json
import os
import shutil
import struct
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PERMANENT = Path("D:/tinyasr-models")
HOME = Path(os.environ.get("TINYASR_HOME")
            or (PERMANENT if PERMANENT.exists() else Path(tempfile.gettempdir()) / "60db-e08-tinyasr"))
LID_FILE = "tinylid.bin.gz"
REVISION = "7a22af6ecb5b28aab96afb92be6b528b079a4d7d"
BASE = f"https://huggingface.co/TelegramMessenger/TinyASR/resolve/{REVISION}/models/"
# Packs that are not on disk are fetched from BASE into memory when first used. TINYASR_FETCH=0 turns that off.
FETCH = os.environ.get("TINYASR_FETCH", "1") != "0"
PACKS_IN_MEMORY = 6  # about 35 MB each
# Languages that several packs have: the pack that was benchmarked here, or the one made for that language.
PREFERRED = {"en": "en-ru-uk", "bn": "bn", "fa": "fa"}
# The detector's labels, and the pack code for each where the names differ.
LID_LABELS = ("af am ar as az ba be bg bn bs ca ku-Sorani cs da de el en es et fa fi fr gu he hi hr hu hy id is it ja "
              "ka kk km ku-Kurmanji kn ko ky lo lt lv mk ml mn mr ms my ne nl no or other pa pl pt ro ru si sk sl sq "
              "sr sv sw ta te tg th tk tl tr tt uk ur uz vi yue zh").split()
LID_CODES = {"no": "no-Bokm\u00e5l", "uz": "uz-Latn", "zh": "zh-Hans"}
LID_KNOWN = {LID_CODES.get(x, x) for x in LID_LABELS}
MAX_WORKERS = int(os.environ.get("TINYASR_MAX_WORKERS", "4"))
CALL_TIMEOUT = 120.0
LINE_LIMIT = 16 * 1024 * 1024


class EngineError(RuntimeError):
    pass


class Busy(EngineError):
    pass


class BadLanguage(ValueError):
    pass


class Catalog:
    """Every published pack (from its config.json) and whether its weights are on disk."""

    def __init__(self, home=HOME):
        self.home = Path(home)
        meta = json.loads((self.home / "meta.json").read_text(encoding="utf-8"))
        self.packs = {}
        for item in meta["siblings"]:
            name = item["rfilename"]
            if not (name.startswith("models/") and name.endswith(".tzf.gz")):
                continue
            pack = name[len("models/"):-len(".tzf.gz")]
            config = self.home / f"{pack}.json"
            if not config.exists():
                continue
            text = json.loads(config.read_text(encoding="utf-8"))["text_config"]
            keys = sorted((k for k in text if k.startswith("lang.") and k.count(".") == 1),
                          key=lambda k: int(k[5:]))
            self.packs[pack] = {
                "languages": [text[k] for k in keys],
                "installed": (self.home / f"{pack}.tzf.gz").exists(),
                "download_bytes": item.get("size"),
            }

    def pack_for(self, code):
        """'HI' -> ('hi-mr-ur', 'hi'), whether or not that pack is installed."""
        found = [(pack != PREFERRED.get(code.lower()), pack, c) for pack, info in self.packs.items()
                 for c in info["languages"] if c.lower() == code.lower()]
        if not found:
            raise BadLanguage(f"unknown language: {code}. Use a code such as 'hi', or 'auto'. See GET /v1/models")
        usable = [f for f in found if FETCH or self.packs[f[1]]["installed"]]
        return min(usable or found)[1:]

    def choices(self, language):
        """'hi' -> ['hi']; 'en,hi' -> both; 'auto' -> every available language the detector knows."""
        asked = list(dict.fromkeys(c.strip() for c in language.split(",") if c.strip()))
        if not asked:
            raise BadLanguage("language is required: a code such as 'hi', a list such as 'en,hi', or 'auto'")
        automatic = [c.lower() for c in asked] == ["auto"]
        if automatic:
            codes = [c for c in dict.fromkeys(LID_CODES.get(x, x) for x in LID_LABELS) if self.has(c)]
        else:
            codes = [self.pack_for(c)[1] for c in asked]
            for c in codes:
                if not self.has(c):
                    raise BadLanguage(f"{c} needs pack '{self.pack_for(c)[0]}', which is not installed")
        if len(codes) > 1:
            if not (self.home / LID_FILE).exists():
                raise BadLanguage("language detection is not installed; send one language code")
            undetectable = [c for c in codes if c not in LID_KNOWN]
            if undetectable:
                raise BadLanguage(f"{', '.join(undetectable)} cannot be detected; send that code on its own")
        return codes, automatic

    def has(self, code):
        try:
            pack = self.pack_for(code)[0]  # raises for a language that no pack covers
            return FETCH or self.packs[pack]["installed"]
        except BadLanguage:
            return False  # the detector knows a few languages that no pack covers


class Worker:
    """One engine process. Serves one job at a time; strictly one reply per frame."""

    def __init__(self, pack, process):
        self.pack, self.process, self.calling = pack, process, False

    @classmethod
    async def start(cls, pack, home=HOME, weights=None):
        node = os.environ.get("TINYASR_NODE") or shutil.which("node")
        if not node:
            raise EngineError("Node.js was not found; set TINYASR_NODE")
        process = await asyncio.create_subprocess_exec(
            node, str(HERE / "engine.cjs"), str(home), pack, "stdin" if weights else "disk",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=LINE_LIMIT)
        worker = cls(pack, process)
        try:
            if weights:
                process.stdin.write(struct.pack("<IB", len(weights), ord("M")))
                process.stdin.write(weights)
                await process.stdin.drain()
            worker.languages = (await worker._reply())["languages"]
        except BaseException:
            worker.kill()
            raise
        return worker

    @property
    def usable(self):
        return self.process.returncode is None and not self.calling

    def kill(self):
        with contextlib.suppress(ProcessLookupError):
            self.process.kill()

    async def _reply(self):
        line = await asyncio.wait_for(self.process.stdout.readline(), CALL_TIMEOUT)
        if not line:
            raise EngineError("the speech engine stopped")
        reply = json.loads(line)
        if "error" in reply:
            raise EngineError(reply["error"])
        return reply

    async def _call(self, kind, payload):
        # `calling` stays set if we are cancelled or time out mid-reply, so the pool discards this worker.
        self.calling = True
        try:
            self.process.stdin.write(struct.pack("<IB", len(payload), kind) + payload)
            await self.process.stdin.drain()
            reply = await self._reply()
        except asyncio.TimeoutError:
            raise EngineError("the speech engine timed out") from None
        except OSError:
            raise EngineError("the speech engine stopped") from None
        except EngineError:
            self.calling = False
            raise
        self.calling = False
        return reply

    async def command(self, **command):
        return await self._call(ord("J"), json.dumps(command).encode())

    async def audio(self, samples):
        return await self._call(ord("A"), samples.astype("<f4", copy=False).tobytes())


class Pool:
    """At most MAX_WORKERS processes; an idle one is replaced when another pack is needed."""

    def __init__(self, limit=MAX_WORKERS, home=HOME):
        self.limit, self.home, self.idle, self.active = limit, home, [], 0
        self.lid, self.lid_lock = None, asyncio.Lock()
        self.fetched, self.fetch_locks = {}, {}

    async def weights(self, pack):
        """None when the pack is on disk, else its bytes from memory or Hugging Face."""
        name = pack + ".tzf.gz"
        if (self.home / name).exists():
            return None
        async with self.fetch_locks.setdefault(pack, asyncio.Lock()):  # callers of one language share one download
            data = self.fetched.pop(pack, None)
            if data is None:
                if not FETCH:
                    raise EngineError(f"pack '{pack}' is not installed")
                try:
                    data = await asyncio.to_thread(self.download, name)
                except OSError as error:
                    raise EngineError(f"could not fetch pack '{pack}' from Hugging Face: {error}") from None
            self.fetched[pack] = data  # last = most recently used
            while len(self.fetched) > PACKS_IN_MEMORY:
                del self.fetched[next(iter(self.fetched))]
            return data

    def download(self, name):
        files = json.loads((self.home / "meta.json").read_text(encoding="utf-8"))["siblings"]
        digest = next(f["lfs"]["sha256"] for f in files if f["rfilename"] == "models/" + name)
        with urllib.request.urlopen(BASE + name, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise OSError("checksum does not match")
        return data

    async def detect(self, speech, codes, automatic):
        """Most likely of `codes` for up to 30 s of speech. One shared process, outside the slot limit."""
        async with self.lid_lock:
            if not (self.lid and self.lid.usable):
                if self.lid:
                    self.lid.kill()
                self.lid = await Worker.start("tinylid", self.home)
            values = (await self.lid.audio(speech[:30 * 16000]))["probabilities"]
        scores = {LID_CODES.get(k, k): v for k, v in zip(LID_LABELS, values)}
        ranked = sorted(((scores[c], c) for c in codes), reverse=True)
        # In a shortlist the customer vouches for the set, so compare within it. For 'auto' keep the raw probability:
        # speech in a language that is not installed then shows up as a low score.
        total = 1.0 if automatic else sum(p for p, _ in ranked) or 1.0
        top = [{"language": c, "probability": round(p / total, 3)} for p, c in ranked[:3]]
        return {**top[0], "sure": top[0]["probability"] >= 0.6, "top": top}

    @contextlib.asynccontextmanager
    async def job(self, pack, **options):
        self.idle = [w for w in self.idle if w.usable]
        if self.active >= self.limit:
            raise Busy(f"all {self.limit} engine slots are in use")
        self.active += 1  # reserved before the first await, so the limit cannot be overshot
        worker = next((w for w in self.idle if w.pack == pack), None)
        try:
            if worker:
                self.idle.remove(worker)
            else:
                if self.active + len(self.idle) > self.limit:
                    self.idle.pop(0).kill()
                worker = await Worker.start(pack, self.home, await self.weights(pack))
            await worker.command(op="open", **options)
            yield worker
        finally:
            self.active -= 1
            if worker:
                if worker.usable:
                    self.idle.append(worker)  # a leftover session is freed by the next "open"
                else:
                    worker.kill()

    async def close(self):
        workers, self.idle, self.lid = self.idle + ([self.lid] if self.lid else []), [], None
        for worker in workers:
            worker.kill()
        await asyncio.gather(*(w.process.wait() for w in workers))
