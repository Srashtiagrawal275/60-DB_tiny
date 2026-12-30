"""Model 2 V5 human listening review: local playback + form (Python standard library only).

    python scripts/v5_listening_review.py            # then open http://127.0.0.1:7870 (list view; /one = one clip per page)
    python scripts/v5_listening_review.py --port 7871

Reads and writes experiments/v5/listening_validation/review_sheet.csv (a blank copy is kept once as
review_sheet.blank.csv; every save also appends to review_log.jsonl). Nothing else is touched.

Blinding: before the reviewer saves a decision for a clip, the page shows only the audio, source, proposed
language label, original transcript and normalised transcript. The automated quality flags, cleanup reasons,
proposed keep/exclude decision, sampling stratum and the model's hypothesis are revealed only after saving.
Clips are shown in a fixed shuffled order so the sheet's grouping by stratum does not leak.
"""
import argparse
import csv
import html
import json
import random
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

D = Path(__file__).resolve().parents[1] / "experiments/v5/listening_validation"
SHEET, BLANK, LOG = D / "review_sheet.csv", D / "review_sheet.blank.csv", D / "review_log.jsonl"
LOCK = threading.Lock()

FIELDS = [  # (column, question, options)
    ("transcript_correct", "Transcript matches the speech?", ["yes", "minor_errors", "no", "unsure"]),
    ("language_label_correct", "Proposed language label correct?", ["yes", "no", "unsure"]),
    ("script_correct", "Script correct (Hindi words in Devanagari, English words in Latin)?", ["yes", "no", "unsure"]),
    ("start_clipped", "Speech cut off at the START?", ["no", "yes", "unsure"]),
    ("end_clipped", "Speech cut off at the END?", ["no", "yes", "unsure"]),
    ("distortion", "Audio distortion?", ["none", "mild", "severe"]),
    ("normalisation_correct", "Normalised spelling correct?", ["n/a", "yes", "no", "unsure"]),
    ("reviewer_decision", "Overall training suitability", ["accept", "reject", "needs_correction", "second_review"]),
]


def load():
    with open(SHEET, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(rows):
    if not BLANK.exists():
        shutil.copy2(SHEET, BLANK)
    tmp = SHEET.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tmp.replace(SHEET)


def unblind():
    p = D / "model_evidence_UNBLIND.csv"
    with open(p, encoding="utf-8-sig", newline="") as f:
        return {r["n"]: r for r in csv.DictReader(f)}


def order(rows):
    ns = [r["n"] for r in rows]
    random.Random(7).shuffle(ns)
    return ns


def page(rows, n, reviewer):
    ns = order(rows)
    by = {r["n"]: r for r in rows}
    r = by[n]
    i = ns.index(n)
    done = sum(1 for x in rows if x["reviewer_decision"])
    prev_n, next_n = ns[i - 1] if i else None, ns[i + 1] if i + 1 < len(ns) else None
    nxt_todo = next((m for m in ns[i + 1:] + ns[:i] if not by[m]["reviewer_decision"]), None)
    e = html.escape
    reviewed = bool(r["reviewer_decision"])
    norm = ""
    if r["normalisation_changed"] == "yes":
        a, b = r["original_transcript"].split(), r["normalised_transcript"].split()
        hl = " ".join(f"<mark>{e(w)}</mark>" if (len(a) == len(b) and a[k] != w) else e(w) for k, w in enumerate(b))
        norm = f"<p><b>Normalised transcript</b> (changed words highlighted):<br><span class=t>{hl}</span></p>"
    else:
        norm = "<p><b>Normalised transcript:</b> <i>same as original</i></p>"
    form = ""
    for col, q, opts in FIELDS:
        radios = " ".join(
            f'<label><input type=radio name={col} value="{o}" {"checked" if r[col] == o else ""} required> {o}</label>'
            for o in opts)
        form += f"<div class=q><b>{e(q)}</b><br>{radios}</div>"
    reveal = ""
    if reviewed:
        u = unblind().get(n, {})
        reveal = f"""<div class=reveal><h3>Revealed after your decision</h3>
        <p><b>Sampling stratum:</b> {e(r['stratum'])} — {e(r['reason_for_inclusion'])}</p>
        <p><b>Cleanup proposal:</b> {e(r['proposed_decision'])} &nbsp; <b>reasons:</b> {e(r['cleanup_reasons'] or '-')}</p>
        <p><b>Automated quality flags:</b> {e(r['quality_flags'])}</p>
        <p><b>Original language label:</b> {e(r['original_language'])}</p>
        <p><b>Model heard:</b> <span class=t>{e(u.get('model_heard', ''))}</span> &nbsp; (CER {e(str(u.get('cer', '')))},
        SNR {e(str(u.get('snr', '')))} dB)</p>
        <p>You can still change your answers above and save again.</p></div>"""
    nav = (f'<a href="/one?n={prev_n}">&larr; previous</a> ' if prev_n else "") + \
          (f'<a href="/one?n={next_n}">next &rarr;</a> ' if next_n else "") + \
          (f'| <a href="/one?n={nxt_todo}">next unreviewed</a>' if nxt_todo else "| all reviewed") + \
          ' | <a href="/">list view</a>'
    return f"""<!doctype html><meta charset=utf-8><title>Listening review {n}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:20px auto;padding:0 12px}}
.t{{font-size:1.3em;line-height:1.6}} .q{{margin:10px 0;padding:6px;background:#f5f5f5}} label{{margin-right:14px}}
.reveal{{border:2px solid #c90;padding:8px 14px;margin-top:16px;background:#fffbe8}} mark{{background:#ffe066}}
.top{{display:flex;justify-content:space-between}}</style>
<div class=top><div><b>Clip {i + 1} / {len(ns)}</b> (sheet #{e(n)}) &nbsp; reviewed {done}/{len(ns)}</div><div>{nav}</div></div>
<p><audio id=a controls autoplay preload=auto src="/audio/{e(n)}.wav" style="width:100%"></audio>
<small>Keys: <b>p</b> play/pause, <b>r</b> replay from start. Duration {e(r['duration_s'])} s.</small></p>
<p><b>Source:</b> {e(r['source'])} &nbsp; <b>Proposed language label:</b> <big>{e(r['proposed_language'])}</big></p>
<p><b>Original transcript:</b><br><span class=t>{e(r['original_transcript'])}</span></p>
{norm}
<form method=post action="/save">
<input type=hidden name=n value="{e(n)}">
{form}
<div class=q><b>Comments</b> (what is wrong, or the corrected transcript if needed)<br>
<textarea name=reviewer_comments rows=3 style="width:100%">{e(r['reviewer_comments'])}</textarea></div>
<p>Reviewer name: <input name=reviewer value="{e(r['reviewer'] or reviewer)}" required>
<button type=submit style="font-size:1.1em">Save</button></p>
</form>
{reveal}
<script>const a=document.getElementById('a');document.addEventListener('keydown',ev=>{{
if(ev.target.tagName==='TEXTAREA'||ev.target.tagName==='INPUT'&&ev.target.type!=='radio')return;
if(ev.key==='p'){{a.paused?a.play():a.pause()}} if(ev.key==='r'){{a.currentTime=0;a.play()}}}});</script>"""


DEFAULTS = {"transcript_correct": "yes", "language_label_correct": "yes", "script_correct": "yes",
            "start_clipped": "no", "end_clipped": "no", "distortion": "none", "reviewer_decision": "accept"}
SHORT = {"transcript_correct": "Transcript", "language_label_correct": "Lang label", "script_correct": "Script",
         "start_clipped": "Start cut", "end_clipped": "End cut", "distortion": "Distortion",
         "normalisation_correct": "Spelling norm", "reviewer_decision": "DECISION"}


def defaults_for(r):
    d = dict(DEFAULTS)
    d["normalisation_correct"] = "yes" if r["normalisation_changed"] == "yes" else "n/a"
    return d


def reveal_info(r):
    u = unblind().get(r["n"], {})
    return {"stratum": r["stratum"], "why": r["reason_for_inclusion"], "proposal": r["proposed_decision"],
            "reasons": r["cleanup_reasons"] or "-", "flags": r["quality_flags"], "orig_lang": r["original_language"],
            "heard": u.get("model_heard", ""), "cer": u.get("cer", ""), "snr": u.get("snr", "")}


def apply_save(f):
    with LOCK:
        rows = load()
        r = next((x for x in rows if x["n"] == f.get("n")), None)
        if r is None:
            return None
        for col, _, opts in FIELDS:
            if f.get(col) in opts:
                r[col] = f[col]
        r["reviewer_comments"] = f.get("reviewer_comments", "").strip()
        r["reviewer"] = f.get("reviewer", "").strip()
        r["reviewed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save(rows)
        with open(LOG, "a", encoding="utf-8") as lf:
            lf.write(json.dumps({k: r[k] for k in ["n", "clip_id", "reviewed_at", "reviewer", "reviewer_comments"]
                                 + [c for c, _, _ in FIELDS]}, ensure_ascii=False) + "\n")
        return r


def list_page(rows):
    e = html.escape
    by = {r["n"]: r for r in rows}
    ns = order(rows)
    done = sum(1 for r in rows if r["reviewer_decision"])
    cards = []
    for i, n in enumerate(ns, 1):
        r = by[n]
        reviewed = bool(r["reviewer_decision"])
        vals = {c: r[c] for c, _, _ in FIELDS} if reviewed else defaults_for(r)
        if r["normalisation_changed"] == "yes":
            a, b = r["original_transcript"].split(), r["normalised_transcript"].split()
            hl = " ".join(f"<mark>{e(w)}</mark>" if (len(a) == len(b) and a[k] != w) else e(w) for k, w in enumerate(b))
            norm = f'<div><small>normalised:</small> <span class=t>{hl}</span></div>'
        else:
            norm = ""
        qs = ""
        for col, _, opts in FIELDS:
            if col == "normalisation_correct" and r["normalisation_changed"] != "yes":
                qs += f'<input type=hidden name={col} value="n/a">'
                continue
            radios = "".join(f'<label><input type=radio name="{col}" value="{o}" {"checked" if vals[col] == o else ""}>{o}</label>'
                             for o in opts)
            cls = " dec" if col == "reviewer_decision" else ""
            qs += f'<div class="q{cls}"><span class=ql>{SHORT[col]}</span>{radios}</div>'
        rv = json.dumps(reveal_info(r), ensure_ascii=False) if reviewed else ""
        cards.append(f"""<form class="card{' saved' if reviewed else ''}" id="c{e(n)}" data-n="{e(n)}" data-reveal='{e(rv)}' onsubmit="return false">
<div class=hd><b>{i}/{len(ns)}</b> <small>#{e(n)} · {e(r['source'])} · {e(r['duration_s'])} s</small>
 · label <b class=lab>{e(r['proposed_language'])}</b> <span class=st>{'saved' if reviewed else ''}</span></div>
<audio controls preload=none src="/audio/{e(n)}.wav"></audio>
<div class=t>{e(r['original_transcript'])}</div>{norm}
<input type=hidden name=n value="{e(n)}">
<div class=qs>{qs}</div>
<div class=row><input name=reviewer_comments placeholder="comment / corrected transcript (optional)" value="{e(r['reviewer_comments'])}">
<button type=button class=ok onclick="allFine(this.form)">All fine → Accept</button>
<button type=button onclick="saveCard(this.form)">Save</button></div>
<div class=reveal></div></form>""")
    return f"""<!doctype html><meta charset=utf-8><title>Listening review (list)</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1000px;margin:0 auto;padding:0 10px}}
.bar{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:6px 0;z-index:9;display:flex;gap:16px;align-items:center;flex-wrap:wrap}}
.card{{border:2px solid #bbb;border-radius:6px;padding:8px 10px;margin:10px 0}} .card.cur{{border-color:#36c;box-shadow:0 0 0 2px #36c3}}
.card.saved{{border-color:#2a2;background:#f4fff4}} .card.saved.cur{{border-color:#36c}} .hidesaved .card.saved{{display:none}}
audio{{width:100%;height:32px}} .t{{font-size:1.2em;line-height:1.5;margin:4px 0}} mark{{background:#ffe066}}
.qs{{display:grid;grid-template-columns:1fr 1fr;gap:2px 14px;font-size:.92em}} .q{{white-space:nowrap}} .q.dec{{grid-column:1/3;font-weight:600}}
.ql{{display:inline-block;width:95px;color:#555}} label{{margin-right:10px}} .row{{display:flex;gap:8px;margin-top:6px}}
.row input{{flex:1;padding:4px}} button{{padding:4px 12px}} .ok{{background:#2a2;color:#fff;border:0;border-radius:4px;font-weight:600}}
.reveal:not(:empty){{margin-top:6px;padding:6px;background:#fffbe8;border:1px solid #c90;font-size:.9em}} .st{{color:#2a2;font-weight:600}} .lab{{font-size:1.15em}}</style>
<div class=bar><b>Reviewed <span id=done>{done}</span>/{len(ns)}</b>
<label>Reviewer: <input id=who size=12></label>
<label><input type=checkbox id=hs onchange="document.body.classList.toggle('hidesaved',this.checked)"> hide saved</label>
<small>Keys (current card, blue): <b>a</b> all fine→accept · <b>s</b> save · <b>p</b> play/pause · <b>r</b> replay · <b>j/k</b> next/prev.
Answers start at "no problem": change only what is wrong.</small> <a href="/one">one-by-one view</a></div>
{''.join(cards)}
<script>
const who=document.getElementById('who'); who.value=localStorage.getItem('reviewer')||'';
who.onchange=()=>localStorage.setItem('reviewer',who.value);
const cards=[...document.querySelectorAll('.card')]; let cur=null;
function show(c){{const d=c.dataset.reveal; if(!d)return; const v=JSON.parse(d);
 c.querySelector('.reveal').innerHTML='<b>Revealed:</b> proposal <b>'+v.proposal+'</b> ('+esc(v.reasons)+') · flags: '+esc(v.flags)+
 ' · original label '+v.orig_lang+' · stratum '+esc(v.stratum)+'<br>model heard: <span style="font-size:1.1em">'+esc(v.heard)+'</span> (CER '+v.cer+', SNR '+v.snr+' dB)';}}
function esc(s){{return String(s).replace(/[&<>]/g,m=>({{'&':'&amp;','<':'&lt;','>':'&gt;'}}[m]))}}
cards.forEach(show);
function setCur(c,play){{ if(cur)cur.classList.remove('cur'); cur=c; if(!c)return; c.classList.add('cur');
 c.scrollIntoView({{block:'center',behavior:'smooth'}}); if(play){{const a=c.querySelector('audio'); a.currentTime=0; a.play();}} }}
cards.forEach(c=>c.addEventListener('mousedown',()=>{{if(cur!==c){{if(cur)cur.classList.remove('cur');cur=c;c.classList.add('cur');}}}}));
document.querySelectorAll('audio').forEach(a=>a.addEventListener('play',()=>document.querySelectorAll('audio').forEach(b=>{{if(b!==a)b.pause()}})));
function nextOpen(c){{const i=cards.indexOf(c); return cards.slice(i+1).find(x=>!x.classList.contains('saved'))||cards.find(x=>!x.classList.contains('saved'));}}
async function saveCard(c){{
 if(!who.value.trim()){{alert('Enter your reviewer name at the top first.');who.focus();return;}}
 const fd=new URLSearchParams(new FormData(c)); fd.set('reviewer',who.value.trim());
 const res=await fetch('/api/save',{{method:'POST',body:fd}}); if(!res.ok){{alert('Save failed: '+res.status);return;}}
 const v=await res.json(); const was=c.classList.contains('saved'); c.classList.add('saved'); c.querySelector('.st').textContent='saved';
 c.dataset.reveal=JSON.stringify(v.reveal); show(c); document.getElementById('done').textContent=v.done;
 c.querySelector('audio').pause(); if(!was){{const nx=nextOpen(c); if(nx)setCur(nx,true);}}
}}
function allFine(c){{ c.querySelectorAll('.q input[type=radio]').forEach(x=>{{x.checked=x.defaultChecked&&false}});
 const d={json.dumps(DEFAULTS)}; for(const k in d){{const x=c.querySelector('input[name='+k+'][value="'+d[k]+'"]'); if(x)x.checked=true;}}
 const nm=c.querySelector('input[name=normalisation_correct][value=yes]'); if(nm)nm.checked=true;
 saveCard(c);}}
document.addEventListener('keydown',ev=>{{ if(ev.target.tagName==='INPUT'&&ev.target.type!=='radio')return; if(!cur)return;
 const a=cur.querySelector('audio'); const k=ev.key;
 if(k==='a')allFine(cur); else if(k==='s')saveCard(cur); else if(k==='p')(a.paused?a.play():a.pause());
 else if(k==='r'){{a.currentTime=0;a.play();}} else if(k==='j'){{const i=cards.indexOf(cur);if(i+1<cards.length)setCur(cards[i+1],false);}}
 else if(k==='k'){{const i=cards.indexOf(cur);if(i>0)setCur(cards[i-1],false);}} else return; ev.preventDefault();}});
setCur(cards.find(x=>!x.classList.contains('saved'))||cards[0],false);
</script>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, ctype="text/html; charset=utf-8", code=200, headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path.startswith("/audio/"):
            name = Path(u.path).name
            p = D / "audio" / name
            if p.parent != D / "audio" or not p.exists():
                return self.send(b"not found", "text/plain", 404)
            return self.send(p.read_bytes(), "audio/wav")
        rows = load()
        if u.path == "/":
            return self.send(list_page(rows).encode("utf-8"))
        ns = order(rows)
        q = parse_qs(u.query)
        n = (q.get("n") or [None])[0]
        if n not in ns:
            n = next((m for m in ns if not next(r for r in rows if r["n"] == m)["reviewer_decision"]), ns[0])
        self.send(page(rows, n, (q.get("reviewer") or [""])[0]).encode("utf-8"))

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8")
        f = {k: v[0] for k, v in parse_qs(body, keep_blank_values=True).items()}
        r = apply_save(f)
        if r is None:
            return self.send(b"unknown clip", "text/plain", 400)
        if urlparse(self.path).path == "/api/save":
            done = sum(1 for x in load() if x["reviewer_decision"])
            return self.send(json.dumps({"ok": True, "done": done, "reveal": reveal_info(r)}, ensure_ascii=False)
                             .encode("utf-8"), "application/json")
        self.send(b"", headers={"Location": f"/one?n={r['n']}"}, code=303)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7870)
    ap.add_argument("--dir", default=str(D), help="review folder (default: the real one)")
    a = ap.parse_args()
    D = Path(a.dir)
    SHEET, BLANK, LOG = D / "review_sheet.csv", D / "review_sheet.blank.csv", D / "review_log.jsonl"
    print(f"Listening review: http://127.0.0.1:{a.port}   ({SHEET})")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
