"""Local web UI to test the accuracy of Model 2 after the full run (owner 2026-12-18: "make a user interface where i
can test the current accuracy"). Local only (http://127.0.0.1:7861); nothing is shared or uploaded.

Compares three checkpoints side by side: Model 2 final (u36200), Model 2 best (u35000), original Model 2 (u4000).
Tabs:
  1. Try it        - microphone / file; optionally type what you said to get word and character accuracy.
  2. Random clip   - one held-out clip (speakers never seen in training): reference vs each model.
  3. Accuracy test - N random held-out clips from a test set and language: word / character accuracy per model.
  4. Training results - accuracy at every evaluation of the full run (from the run's own log).

    .venv310gpu/Scripts/python scripts/demo_ui_v4.py [--cpu] [--port 7861]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from demo_ui import load, to16k, transcribe  # noqa: E402
from src.data.packed import PackedAudio  # noqa: E402
from src.evaluation.metrics import edit_distance  # noqa: E402
from src.text.normalize import normalize_for_asr  # noqa: E402

CK = Path("C:/STT-60db-data-c/checkpoints/v4_full_run1")
MODELS = {
    "Model 2 final (update 36,200)": CK / "final_u036200.ckpt",
    "Model 2 best (update 35,000)": CK / "best_u035000.ckpt",
    "Original Model 2 (update 4,000, 42.7 h)": ROOT / "experiments/v3_zf2/m2_v3_r1_20261215/run/ckpt_u004000.ckpt",
}
RUN_LOG = CK / "log_final.jsonl"
SETS = {"Vaani (new speakers, main test)": "v3_eval_vaani", "NISP (new speakers, read speech)": "v3_eval_nisp",
        "v1 (hardest: IndicVoices / MUCS / People's Speech)": "v1_val"}
LANGS = {"Hindi": "hi", "Hinglish": "hi-en", "English": "en"}
CHUNK_S = 30  # long uploads are decoded in 30 s pieces to keep GPU memory small


def counts(ref, hyp):
    """(word errors, ref words, char errors, ref chars) after the same normalization as training/scoring."""
    r, h = normalize_for_asr(ref), normalize_for_asr(hyp)
    return (edit_distance(r.split(), h.split()), len(r.split()),
            edit_distance(list(r.strip()), list(h.strip())), len(r.strip()))


def acc(err, tot):
    return f"{max(0.0, 100 * (1 - err / tot)):.1f} %" if tot else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--port", type=int, default=7861)
    a = ap.parse_args()
    import gradio as gr
    device = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    models = {}
    for name, p in MODELS.items():
        if p.exists():
            models[name] = load(p, device)
            print(f"loaded {name}: {p}", flush=True)
        else:
            print(f"missing, skipped: {p}", flush=True)
    names = list(models)
    packed = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    ds = {n: PackedAudio(packed, n) for n in SETS.values()}

    def run(name, w):
        m, feat, tok, _ = models[name]
        parts = [transcribe(m, feat, tok, w[i:i + CHUNK_S * 16000], device)[0]
                 for i in range(0, len(w), CHUNK_S * 16000) if len(w[i:i + CHUNK_S * 16000]) >= 1600]
        return " ".join(p for p in parts if p)

    def pool(set_label, lang_label):
        d, L = ds[SETS[set_label]], LANGS[lang_label]
        return d, [i for i, it in enumerate(d.items) if it["language"] == L and it["n"] / 16000 <= 30]

    # 1. Try it
    def on_audio(audio, ref):
        if audio is None:
            return [], "Record or upload audio first."
        sr, x = audio
        w = to16k(sr, x)
        if len(w) < 1600:
            return [], "Audio too short (need at least 0.1 s)."
        rows = []
        for n in names:
            t0 = time.time()
            hyp = run(n, w)
            dt = time.time() - t0
            if ref.strip():
                we, wn, ce, cn = counts(ref, hyp)
                rows.append([n, hyp, acc(we, wn), acc(ce, cn), f"{dt * 1000:.0f} ms"])
            else:
                rows.append([n, hyp, "-", "-", f"{dt * 1000:.0f} ms"])
        note = f"{len(w) / 16000:.1f} s of audio, running on {device}."
        if not ref.strip():
            note += " Type what you said in the box to get the accuracy."
        return rows, note

    # 2. Random clip
    def on_clip(set_label, lang_label):
        d, idx = pool(set_label, lang_label)
        if not idx:
            return None, "", [], ""
        i = random.choice(idx)
        it = d.items[i]
        w = d.wav(i)
        rows = []
        for n in names:
            hyp = run(n, w)
            we, wn, ce, cn = counts(it["text"], hyp)
            rows.append([n, hyp, acc(we, wn), acc(ce, cn)])
        return (16000, (w * 32767).astype(np.int16)), it["text"], rows, it["id"]

    # 3. Accuracy test
    def on_test(set_label, lang_label, n_clips, seed, chosen, progress=gr.Progress()):
        chosen = [n for n in names if n in chosen]
        if not chosen:
            return [], [], "Pick at least one model."
        d, idx = pool(set_label, lang_label)
        if not idx:
            return [], [], "No clips for this language in this test set."
        rnd = random.Random(int(seed))
        pick = rnd.sample(idx, min(int(n_clips), len(idx)))
        tot = {n: [0, 0, 0, 0] for n in chosen}
        per_clip = []
        t0 = time.time()
        for k, i in enumerate(progress.tqdm(pick, desc="Decoding clips")):
            it = d.items[i]
            w = d.wav(i)
            first = None
            for n in chosen:
                hyp = run(n, w)
                c = counts(it["text"], hyp)
                for j in range(4):
                    tot[n][j] += c[j]
                if first is None:
                    first = (hyp, c)
            hyp, c = first
            per_clip.append([it["text"], hyp, acc(c[0], c[1]), acc(c[2], c[3]), c[0] / max(c[1], 1)])
        rows = [[n, acc(t[0], t[1]), acc(t[2], t[3]), f"{t[0] / max(t[1], 1):.3f}", f"{t[2] / max(t[3], 1):.3f}"]
                for n, t in tot.items()]
        worst = [r[:4] for r in sorted(per_clip, key=lambda r: -r[4])[:15]]
        hrs = sum(d.items[i]["n"] for i in pick) / 16000 / 3600
        note = (f"{len(pick)} clips ({hrs * 60:.1f} min of audio) of {lang_label} from {set_label}, "
                f"seed {int(seed)}, in {time.time() - t0:.0f} s on {device}. "
                f"Whole test set has {len(idx)} {lang_label} clips; the official numbers in tab 4 use all of them.")
        return rows, worst, note

    # 4. Training results
    def results():
        rows = []
        if not RUN_LOG.exists():
            return [], []
        for line in open(RUN_LOG, encoding="utf-8"):
            d = json.loads(line)
            if "eval_update" not in d:
                continue
            row = [d["eval_update"]]
            for s in ("v3_eval_vaani", "v3_eval_nisp", "v1_val"):
                pl = d["eval"][s]["rnnt"]["per_language"]
                for L in ("hi", "hi-en", "en"):
                    row.append(f"{100 * (1 - pl[L]['wer']):.0f} / {100 * (1 - pl[L]['cer']):.0f}"
                               if L in pl and pl[L]["clips"] else "-")
            rows.append(row)
        head = ["update"] + [f"{s} {L}" for s in ("Vaani", "NISP", "v1") for L in ("hi", "hi-en", "en")]
        return head, rows

    head, rrows = results()
    first = names[0] if names else ""
    with gr.Blocks(title="STT Model 2 - accuracy test") as app:
        gr.Markdown("## Hindi / English / Hinglish speech-to-text: Model 2 after the full training run\n"
                    f"Zipformer2, 16.25 M parameters, about 20 MB on the phone. Running on **{device}**, local only. "
                    "Accuracy = 100 % − error rate (higher is better). Greedy decoding (no beam search yet).")
        with gr.Tab("1. Try it"):
            inp = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Speak or upload (any sample rate)")
            ref = gr.Textbox(label="What you said (optional, for accuracy). Write Hindi in Devanagari, "
                                   "English and Hinglish English words in English letters, e.g. 'मुझे meeting में जाना है'")
            btn = gr.Button("Transcribe", variant="primary")
            out = gr.Dataframe(headers=["Model", "Transcript", "Word accuracy", "Character accuracy", "Time"],
                               interactive=False, wrap=True)
            info = gr.Markdown()
            btn.click(on_audio, [inp, ref], [out, info])
        with gr.Tab("2. Random test clip"):
            gr.Markdown("A random held-out clip (speakers never seen in training). Press again for another.")
            with gr.Row():
                sset = gr.Dropdown(list(SETS), value=list(SETS)[0], label="Test set")
                slang = gr.Dropdown(list(LANGS), value="Hindi", label="Language")
            cbtn = gr.Button("Random clip", variant="primary")
            caud = gr.Audio(label="Clip", type="numpy", interactive=False)
            cref = gr.Textbox(label="What was said (reference)")
            cout = gr.Dataframe(headers=["Model", "Output", "Word accuracy", "Character accuracy"],
                                interactive=False, wrap=True)
            cid = gr.Textbox(label="Clip id")
            cbtn.click(on_clip, [sset, slang], [caud, cref, cout, cid])
        with gr.Tab("3. Accuracy test"):
            gr.Markdown("Measures accuracy on many held-out clips at once. Same seed = same clips, so models are "
                        "compared on exactly the same audio. About 0.1–0.3 s per clip per model on the GPU.")
            with gr.Row():
                tset = gr.Dropdown(list(SETS), value=list(SETS)[0], label="Test set")
                tlang = gr.Dropdown(list(LANGS), value="Hindi", label="Language")
            with gr.Row():
                tn = gr.Slider(10, 1000, value=100, step=10, label="Number of clips")
                tseed = gr.Number(value=1, precision=0, label="Seed")
            tmod = gr.CheckboxGroup(names, value=names, label="Models")
            tbtn = gr.Button("Run accuracy test", variant="primary")
            tout = gr.Dataframe(headers=["Model", "Word accuracy", "Character accuracy", "WER", "CER"],
                                interactive=False)
            tinfo = gr.Markdown()
            gr.Markdown(f"**Hardest clips** for the first selected model (normally {first}):")
            tworst = gr.Dataframe(headers=["Reference", "Model output", "Word accuracy", "Character accuracy"],
                                  interactive=False, wrap=True)
            tbtn.click(on_test, [tset, tlang, tn, tseed, tmod], [tout, tworst, tinfo])
        with gr.Tab("4. Training results"):
            gr.Markdown("Official results of the full run on the complete test sets: **word / character accuracy %** "
                        "at every evaluation (main RNN-T output, greedy). Original Model 2 at update 4,000: "
                        "Vaani hi 60/78, hi-en 56/73, en 52/75.")
            gr.Dataframe(headers=head, value=rrows, interactive=False)
    app.queue().launch(server_name="127.0.0.1", server_port=a.port, share=False, inbrowser=False)


if __name__ == "__main__":
    main()
