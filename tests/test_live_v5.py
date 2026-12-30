import threading
from types import SimpleNamespace

import numpy as np
import pytest
import sounddevice as sd
import soxr
from src.streaming.live_v5 import CK, Session, Inbox, capture, load, sf, torch

stamp = SimpleNamespace(inputBufferAdcTime=1., currentTime=1.04)


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(2)
    return load()


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000, 96000])
def test_resample(model, rate):
    x = np.random.default_rng(1).uniform(-.8,.8,(rate+111,2)).astype("float32")
    s = Session(*model, rate, 2)
    s.feed(x[:0],0)
    for i in range(0,len(x),1871):
        s.feed(x[i:i+1871],i)
    s.finish()
    import hashlib
    mono = x.mean(axis=1)
    ref = soxr.resample(mono,rate,16000,quality="HQ") if rate!=16000 else mono
    assert s.pcm.digest()==hashlib.sha256(ref.tobytes()).digest()
    with pytest.raises(ValueError):
        s.finish()


def test_packets(model):
    s = Session(*model,16000,1)
    for x in [np.array([[np.nan]],np.float32), np.zeros((32001,1),np.float32),
              np.zeros((100,2),np.float32),np.zeros((3,1))]:
        with pytest.raises(ValueError):
            s.feed(x,0)
    x = np.ones((1,1),np.float32)
    for offset in [1,0,0]:
        if offset==s.count:
            s.feed(x,offset)
        else:
            with pytest.raises(ValueError):
                s.feed(x,offset)
    inbox = Inbox(16000,1)
    for _ in range(128):
        inbox.callback(x,1,stamp,None)
    with pytest.raises(sd.CallbackAbort):
        inbox.callback(x,1,stamp,None)
    assert "overflow" in inbox.error
    with pytest.raises(sd.CallbackAbort):
        Inbox(16000,1).callback(x,1,stamp,"device overflow")


@pytest.mark.parametrize("mode",["denied","disconnected","normal"])
def test_capture(model, monkeypatch, tmp_path, mode):
    stop = threading.Event()
    events = []
    with np.load(CK.parent/"dev_audio.npz") as d:
        x = d[d.files[0]].astype("float32")[:,None]/32768
    class Fake:
        def __init__(self, callback, **kw):
            if mode=="denied":
                raise PermissionError()
            self.callback = callback
            self.active = mode=="normal"

        def __enter__(self):
            if self.active:
                for i in range(0,len(x),4093):
                    block = x[i:i+4093]
                    self.callback(block,len(block),stamp,None)
                stop.set()
            return self

        def stop(self):
            self.active = False

        def __exit__(self,*args):
            pass

    monkeypatch.setattr(sd,"InputStream",Fake)
    monkeypatch.setattr(sd,"query_devices",lambda *a: dict(default_samplerate=16000,max_input_channels=1,name="fixture"))
    def run():
        return capture(*model,0,stop,lambda k,t: events.append((k,t)),folder=tmp_path)
    if mode!="normal":
        with pytest.raises(PermissionError if mode=="denied" else RuntimeError):
            run()
        assert not any(k=="final" for k,t in events)
        return
    for _ in range(2):
        events.clear()
        report,p,path = run()
        assert p["exact"] and p["token_equal"] and p["raw_equal"] and p["pcm_equal"]
        assert events[-1][0]=="final" and any(k=="partial" for k,t in events)
        assert report["input_frames"]==len(x)
        assert np.array_equal(sf.read(path,dtype="float32")[0],x[:,0])
    assert len(list(tmp_path.glob("*.wav")))==2
