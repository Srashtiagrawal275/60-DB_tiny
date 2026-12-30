"""Local, explicit-stop V5 microphone UI. Start with python scripts/live_v5.py."""
import argparse
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk, messagebox

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(sys.prefix) / "live_deps"))
import sounddevice as sd
from src.streaming.live_v5 import load, capture, torch, clock


class App:
    def __init__(self, root, backend):
        self.root = root
        self.backend = backend
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.busy = False
        self.model = None
        root.title("V5 • Local transcription")
        root.geometry("780x620")
        main = ttk.Frame(root, padding=20)
        main.pack(fill="both", expand=True)
        ttk.Label(main, text="Live transcription", font=("Segoe UI", 18)).pack(anchor="w")
        self.status = tk.StringVar()
        ttk.Label(main, textvariable=self.status, wraplength=710).pack(anchor="w", pady=8)
        self.device = ttk.Combobox(main, state="readonly")
        self.device.pack(fill="x")
        bar = ttk.Frame(main)
        bar.pack(fill="x", pady=12)
        self.buttons = []
        for title, cmd in [("Start microphone", self.start), ("Stop microphone", self.stop.set),
                           ("Clear", self.clear), ("Refresh devices", self.refresh)]:
            button = ttk.Button(bar, text=title, command=cmd)
            button.pack(side="left", padx=3)
            self.buttons.append(button)
        self.box = {}
        for key, title in [("partial", "Live partial • provisional"), ("final", "Final transcript")]:
            ttk.Label(main, text=title).pack(anchor="w")
            widget = tk.Text(main, height=6, wrap="word", font=("Nirmala UI", 13), state="disabled")
            widget.pack(fill="both", expand=True, pady=5)
            self.box[key] = widget
        ttk.Label(main, text="Stop ends the utterance. Clear only clears the display. Audio stays in your local V5Private folder.").pack()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()
        self.poll()

    def refresh(self):
        try:
            values = [f"{i} • {d['name']} • {int(d['default_samplerate'])} Hz"
                      for i, d in enumerate(sd.query_devices()) if d["max_input_channels"]]
            self.device["values"] = values
            self.device.set(next((x for x in values if x.split()[0]==str(sd.default.device[0])),
                                 values[0] if values else ""))
            self.status.set("Input listed • idle" if values else "No microphone. Reconnect and restart.")
        except Exception as e:
            self.status.set(str(e))

    def display(self, key, text):
        w = self.box[key]
        w.configure(state="normal")
        w.delete("1.0", "end")
        w.insert("end", text)
        w.see("end")
        w.configure(state="disabled")

    def clear(self):
        for k in self.box:
            self.display(k, "")

    def start(self):
        if self.busy or not self.device.get():
            return
        if not messagebox.askyesno("Local recording", "Save original microphone audio and transcripts privately on this PC? Start only with consent from everyone present."):
            return
        self.busy = True
        self.stop.clear()
        self.clear()
        self.device.configure(state="disabled")
        for i, button in enumerate(self.buttons):
            button.configure(state="normal" if i==1 else "disabled")
        self.status.set("Checking model and device…")
        threading.Thread(target=self.worker, args=(int(self.device.get().split()[0]),)).start()

    def worker(self, device):
        def notify(k, text):
            self.events.put((k, text))
        try:
            if self.model is None:
                t = clock()
                self.model = load(self.backend)
                self.load_s = clock() - t
            if self.stop.is_set():
                notify("status", "Cancelled")
                return
            report, result, path = capture(*self.model, device, self.stop, notify)
            ok = result.get("token_equal") and result["exact"] and not result["classification"]
            status = "Parity passed" if ok else str(result["classification"] or result.get("offline_skip","Check mismatch"))
            notify("status", f"Stopped • {status} • Load {self.load_s:.2f}s • Saved {path}")
        except Exception as e:
            notify("status", f"Stopped • {e}. Check microphone permissions and connection. Restart after reconnect if needed.")
        finally:
            notify("done", "")

    def poll(self):
        while not self.events.empty():
            k, text = self.events.get_nowait()
            if k == "status":
                self.status.set(text)
            elif k == "done":
                self.busy = False
                self.device.configure(state="readonly")
                for b in self.buttons:
                    b.configure(state="normal")
            else:
                if k == "final":
                    self.clear()
                    self.status.set("Stopped • comparing saved audio")
                self.display(k, text)
        self.buttons[1].configure(state="normal" if self.busy else "disabled")
        self.root.after(60, self.poll)

    def close(self):
        if self.busy:
            self.stop.set()
            self.root.after(200, self.close)
        else:
            self.root.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["cpu","cuda"], default="cpu")
    torch.set_num_threads(2)
    root = tk.Tk()
    app = App(root, parser.parse_args().backend)
    root.mainloop()
