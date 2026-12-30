from pathlib import Path
import hashlib
import json
import time
import gradio as gr
import numpy as np
import soundfile as sf
import soxr
import torch
from src.models.zipformer2.asr_model import Zipformer2Transducer
from src.streaming.v5_r1 import V5Stream
from src.text.tokenizer import Tokenizer

BASE = Path(__file__).resolve().parent
config = json.loads((BASE / "config.json").read_text())
torch.set_num_threads(2)
for filename, name in [("model.pt", "weights"), ("tokenizer.json", "tokenizer")]:
    if hashlib.sha256((BASE / filename).read_bytes()).hexdigest() != config[name]:
        raise RuntimeError("Model artifact check failed")
tok = Tokenizer.load(BASE / "tokenizer.json")
model = Zipformer2Transducer(80, len(tok), **config["preset"])
model.load_state_dict(torch.load(BASE / "model.pt", map_location="cpu", weights_only=True), strict=True)
model.eval()

@torch.inference_mode()
def transcribe(path):
    if not path:
        raise gr.Error("Record a clip or upload audio first.")
    start = time.perf_counter()
    try:
        with sf.SoundFile(path) as f:
            rate = f.samplerate
            if not 8000 <= rate <= 192000 or not 1 <= f.channels <= 8:
                raise gr.Error("Please use a standard mono or stereo recording.")
            if not 0.25 <= len(f) / rate <= 60:
                raise gr.Error("Use a clip between 0.25 and 60 seconds.")
            stream = V5Stream(model)
            rs = soxr.ResampleStream(rate,16000,1,quality="HQ") if rate != 16000 else None
            n = 0
            for block in f.blocks(blocksize=997,dtype="float32",always_2d=True):
                n += len(block)
                x = block.mean(1,dtype=np.float32)
                if not np.isfinite(x).all():
                    raise gr.Error("Invalid audio samples.")
                y = rs.resample_chunk(x) if rs else x
                stream.push(torch.from_numpy(y))
            tail = rs.resample_chunk(np.empty(0,np.float32),last=True) if rs else np.empty(0,np.float32)
            stream.push(torch.from_numpy(tail),final=True)
    except sf.LibsndfileError:
        raise gr.Error("Could not read the file. Try a WAV recording.") from None
    text = tok.decode(stream.dec["hyps"][0]).strip()
    if not text:
        return "", "No words detected. Try speaking closer to the microphone."
    return text, f"{n/rate:.1f} s of audio  ·  {time.perf_counter()-start:.2f} s processing  ·  {len(text.split())} words"

with gr.Blocks(title="60db · Model 2", delete_cache=(600,600)) as demo:
    gr.Markdown("### 60db  /  MODEL 2 V5\n# Turn speech into text\nSpeak in Hindi, Indian English or Hinglish. Record up to 60 seconds, stop, then select **Transcribe**.")
    with gr.Row():
        with gr.Column():
            clip = gr.Audio(sources=["microphone","upload"],type="filepath",format="wav",label="Your recording")
            with gr.Row():
                go = gr.Button("Transcribe",variant="primary")
                clear = gr.Button("Clear")
        with gr.Column():
            result = gr.Textbox(label="Transcript",lines=6,interactive=False,placeholder="Your words will appear here.")
            status = gr.Markdown("")
    gr.Markdown("**Try saying**  “आज मेरी meeting थोड़ा late शुरू होगी।”\n\nAudio is processed on this private Space. Only submit recordings you have permission to share.")
    with gr.Accordion("How accurate is this model?",open=False):
        gr.Markdown("**71.06% word accuracy** on 1,714 Vaani development recordings. On a separate small test of 14 microphone clips, word accuracy was **35.82%**. Word accuracy is 100% minus WER. Results vary by speaker and recording conditions.")
    go.click(transcribe,inputs=clip,outputs=[result,status],api_name="transcribe",concurrency_limit=1)
    clear.click(lambda: (None,"",""),outputs=[clip,result,status],queue=False)
if __name__=="__main__":
    demo.queue(max_size=12).launch()
