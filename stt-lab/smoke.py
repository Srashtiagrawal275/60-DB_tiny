"""Local integration check. Run from stt-lab with the API running."""
import json, io, wave, os
from pathlib import Path
import numpy as np
import requests
from websockets.sync.client import connect

base = "127.0.0.1:" + os.getenv("STT_PORT", "8787")
url = "http://" + base
for endpoint in ("/test", "/docs", "/readyz", "/openapi.json", "/v1/languages"):
    requests.get(url+endpoint, timeout=10).raise_for_status()
root = Path(__file__).resolve().parents[1] / "reports/TINYASR_BENCHMARK"
with (root/"panel.jsonl").open(encoding="utf8") as f:
    row = next(r for r in map(json.loads, f) if r["lang"]=="en" and r["condition"]=="original")
samples = np.fromfile(root/"audio.f32", dtype="<f4", count=row["n"], offset=row["offset"])
pcm = np.clip(samples * 32768,-32768,32767).astype("<i2").tobytes()
buf = io.BytesIO()
with wave.open(buf,"wb") as w:
    w.setparams((1,2,16000,0,"NONE","NONE"))
    w.writeframes(pcm)
def post(mode,langs):
    return requests.post(url+"/v1/transcribe",files={"file":("audio.wav",buf.getvalue())},
                         data={"language_mode":mode,"languages":langs},timeout=60)
assert post("code_switch","hi,en").status_code==400
res = post("compare","hi,en")
assert res.ok,res.text
results = res.json()["results"]
assert [x["language"] for x in results]==["hi","en"]
print("file",ascii(results[1]["text"]))
assert results[1]["text"]
with connect("ws://"+base+"/v1/stream",origin=url,proxy=None) as s:
    def read():
        m=json.loads(s.recv(timeout=30))
        assert m["type"]!="error",m
        return m
    assert read()["type"]=="connected"
    s.send(json.dumps(dict(type="start",languages=["en"],config=dict(encoding="linear",sample_rate=16000))))
    assert read()["type"]=="session_started"
    for i in range(0,len(pcm),640):
        s.send(pcm[i:i+640])
    s.send('{"type":"stop"}')
    while True:
        m=read()
        if m.get("is_final"):
            assert m["text"]
            print("stream",ascii(m["text"]))
            break
    assert read()["type"]=="session_stopped"
print("OK")