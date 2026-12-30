"""Offline paired noise experiment. Only anonymous metrics are exported."""
import csv
import json
from pathlib import Path
from review_live_v5 import folder, state, metrics
from src.streaming.live_v5 import Session, load, np, torch, sf, soxr


def analyze(x):
    y = torch.from_numpy(x)
    win = torch.hann_window(512)
    spec = torch.stft(y, 512, 128, window=win, return_complex=True)
    power = spec.abs().square()
    rms = y.unfold(0, 512, 128).square().mean(1)
    db = 10 * torch.log10(rms.clamp_min(1e-12))
    lo, hi = torch.quantile(db, torch.tensor([.1, .95])).tolist()
    quiet = power.mean(0)
    noise = power[:, quiet <= quiet.quantile(.2)].mean(1, keepdim=True)
    smooth = torch.nn.functional.avg_pool1d(power, 5, 1, 2)
    gain = (1 - noise / smooth.clamp_min(1e-12)).clamp(.2, 1)
    clean = torch.istft(spec * gain, 512, 128, window=win, length=len(x))
    return clean.numpy(), lo, hi


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    model = load()
    review = json.loads(state.read_text(encoding="utf8"))
    rows = []
    for i, key in enumerate(review["order"], 1):
        data, rate = sf.read(folder/(key+".wav"), dtype="float32", always_2d=True)
        x = soxr.resample(data.mean(1), rate, 16000, quality="HQ")
        clean, lo, hi = analyze(x)
        texts = []
        for signal in (x, clean):
            s = Session(*model, 16000, 1)
            for offset in range(0, len(signal), 16000):
                s.feed(signal[offset:offset+16000, None], offset)
            texts.append(s.finish())
        original = json.loads((folder/(key+".parity.json")).read_text(encoding="utf8"))["capture"]
        assert texts[0] == original, i
        refs = review["references"]
        ref = refs.get(key)
        row = dict(clip=i, seconds=round(len(data)/rate, 3), floor_dbfs=round(lo,2),
                   active_dbfs=round(hi,2), contrast_db=round(hi-lo,2),
                   full_scale_samples=int((abs(data)>=1).sum()), changed=int(texts[0]!=texts[1]),
                   status="scored" if ref else "excluded" if key in refs else "pending")
        for name, hyp in zip(["raw","filtered"], texts):
            for label, value in zip(["word_errors","words","char_errors","chars"],
                                    metrics(ref,hyp) if ref else [""]*4):
                row[name+"_"+label] = value
        rows.append(row)
        print(i, row["contrast_db"], texts if ref else "", flush=True)
    out = Path(__file__).resolve().parents[1]/"reports"/"v5_noise"
    out.mkdir(exist_ok=True)
    with (out/"paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run()
