"""Blind listening and scoring for local V5 recordings."""
import json
import os
import sys
import tkinter as tk
import unicodedata
from pathlib import Path
from tkinter import ttk, messagebox

sys.path[:0] = [str(Path(sys.prefix) / "live_deps"), str(Path(__file__).resolve().parents[1])]
import sounddevice as sd
import soundfile as sf
from src.evaluation.metrics import edit_distance

folder = Path(os.environ["LOCALAPPDATA"]) / "V5Private"
state = folder / "review-v1.json"


def normalize(text):
    return " ".join("".join(c for c in unicodedata.normalize("NFC", text).lower()
                            if not unicodedata.category(c).startswith("P")).split())


def metrics(ref, hyp):
    a, b = normalize(ref), normalize(hyp)
    return [edit_distance(a.split(), b.split()), len(a.split()), edit_distance(a, b), len(a)]


def rates(row):
    w, n, c, m = row
    return f"WER {100*w/n:.2f}%     CER {100*c/m:.2f}%" if n else "No scored speech yet"


def main():
    files = sorted(folder.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    data = json.loads(state.read_text(encoding="utf8")) if state.exists() else {
        "order": [p.stem for p in files], "references": {}}
    order, refs = data["order"], data["references"]
    if "--seed" in sys.argv:
        key, sentence = sys.argv[2:4]
        assert key in order
        refs.setdefault(key, sentence)
    hypotheses = {k: json.loads((folder / (k+".parity.json")).read_text(encoding="utf8"))["capture"] for k in order}

    def save():
        rows = {k: metrics(v, hypotheses[k]) for k, v in refs.items() if v}
        data["scores"] = rows
        data["totals"] = [sum(r[i] for r in rows.values()) for i in range(4)]
        tmp = state.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
        tmp.replace(state)

    save()
    if "--check" in sys.argv:
        print(len(order), rates(data["totals"]))
        return
    root = tk.Tk()
    root.title("V5 microphone review")
    root.geometry("760x480")
    panel = ttk.Frame(root, padding=20)
    panel.pack(fill="both", expand=True)
    title = ttk.Label(panel, font=("Segoe UI", 16))
    title.pack(anchor="w")
    summary = ttk.Label(panel)
    summary.pack(anchor="w", pady=8)
    controls = ttk.Frame(panel)
    controls.pack(anchor="w")
    ttk.Label(panel, text="Listen first. Type exactly what you hear, including repeated words. Use Devanagari for Hindi.").pack(anchor="w", pady=10)
    entry = tk.Text(panel, height=4, wrap="word", font=("Nirmala UI", 13))
    entry.pack(fill="both", expand=True)
    actions = ttk.Frame(panel)
    actions.pack(anchor="w", pady=10)
    result = ttk.Label(panel, wraplength=690)
    result.pack(anchor="w")
    pos = next((i for i,k in enumerate(order) if k not in refs), 0)
    drafts = data.setdefault("drafts", {})

    def save_draft():
        key = order[pos]
        value = entry.get("1.0", "end-1c")
        if value == (refs.get(key) or ""):
            drafts.pop(key, None)
        else:
            drafts[key] = value
        save()

    def close():
        save_draft()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)

    def show():
        key = order[pos]
        title.config(text=f"Recording {pos+1} of {len(order)}    /    {sf.info(folder/(key+'.wav')).duration:.1f} seconds")
        summary.config(text=f"{len(data['scores'])} scored    /    {len(refs)-len(data['scores'])} excluded      {rates(data['totals'])}")
        entry.delete("1.0", "end")
        entry.insert("1.0", drafts.get(key, refs.get(key) or ""))
        entry.focus_set()
        result.config(text="Draft saved. Click Save and score to confirm." if key in drafts else
                      ("Saved score    "+rates(data["scores"][key])+"\nModel output    "+hypotheses[key])
                      if refs.get(key) else ("Excluded from scoring" if key in refs else "Model output appears after you save."))

    def move(delta):
        nonlocal pos
        sd.stop()
        save_draft()
        pos = (pos+delta) % len(order)
        show()

    def play():
        try:
            samples, rate = sf.read(folder/(order[pos]+".wav"), dtype="float32")
            sd.play(samples, rate)
        except Exception as exc:
            messagebox.showerror("Playback failed", str(exc))

    def submit(exclude=False, advance=False):
        key = order[pos]
        value = entry.get("1.0", "end-1c").strip()
        if not exclude and not normalize(value):
            return messagebox.showwarning("Missing reference", "Enter the spoken words first.")
        if exclude and not messagebox.askyesno("Exclude", "Exclude this clip from speech accuracy scoring?"):
            return
        refs[key] = None if exclude else value
        drafts.pop(key, None)
        save()
        show()
        if advance:
            for delta in range(1, len(order)):
                if order[(pos+delta) % len(order)] not in refs:
                    move(delta)
                    return
            messagebox.showinfo("Review complete", summary.cget("text"))

    for bar, label, fn in [(controls,"Play",play),(controls,"Stop",sd.stop),
                           (controls,"Previous",lambda: move(-1)),(controls,"Next",lambda: move(1)),
                           (actions,"Save and next unreviewed",lambda: submit(advance=True)),
                           (actions,"Save and score",submit),(actions,"Exclude silence or unclear audio",lambda: submit(True, True))]:
        ttk.Button(bar, text=label, command=fn).pack(side="left", padx=3)
    show()
    root.mainloop()


if __name__ == "__main__":
    main()
