"""Private A/B previews. Never export training speech."""
from v5_v2_mix import *
import html,wave
dest=out/'preview'
dest.mkdir(exist_ok=True)
mix=json.loads((out/'mixes.json').read_text())
rows=list(map(json.loads,(out/'pilot.jsonl').read_text(encoding='utf8').splitlines()))
pcm=[np.memmap(root/'pilot.pcm',dtype='<i2',mode='r') for root in (base,out)]
body=['''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Noise pilot review</title>
<style>body{font:17px/1.5 system-ui;background:#f2f6fa;color:#183047;max-width:840px;margin:2em auto;padding:1em}article{background:white;border-radius:12px;padding:1em;margin-bottom:1em}label{display:block}audio{width:100%;height:38px}details{margin-top:1em}</style>
<h1>Noise pilot listening check</h1><p>Private training audio. Check for competing voices, missing endings and distortion. Background playback is boosted for inspection. Speech and mix use the same gain.</p>''']
lib=json.loads((out/'library.json').read_text())
body.append('<p>V2 - 720 examples. Speech-tagged backgrounds appear first. Check that the foreground transcript stays unambiguous.</p><input id="filter" placeholder="Filter by category, language or dB" style="width:90%;padding:12px" oninput="for(let a of document.querySelectorAll(&quot;article&quot;))a.hidden=!a.querySelector(&quot;b&quot;).textContent.toLowerCase().includes(this.value.toLowerCase())">')
def order(m):
    return ('Speech' not in lib.get(m['source'],{}).get('labels',[]),not m['fast'],m['snr'])
for m in sorted(mix,key=order):
    snr=m['snr'];lang=m['lang'];cat=m['category'];rate='fast' if m['fast'] else 'regular'
    i=m['index'];r=rows[i];a=r['offset'];n=r['n']
    x=pcm[0][a:a+n].astype(float)*m['gain'];y=pcm[1][a:a+n].astype(float)
    z=y-x
    body.append(f'<article><b>{lang} / {cat} / {rate} · {snr} dB · row {i}</b>')
    for k,w in [('Speech',x),('Mix',y),('Background',z*14000/np.max(abs(z)))]:
        name=f'{i}-{k}.wav'
        with wave.open(str(dest/name),'wb') as f:
            f.setparams((1,2,16000,n,'NONE','NONE'));f.writeframes(np.rint(w).astype('<i2').tobytes())
        body.append(f'<label>{k}<audio controls preload="none" src="{name}"></audio></label>')
    body.append('<details><summary>Reference and source</summary>'+html.escape(r['text_norm']+' · '+m['source'])+'</details></article>')
(dest/'index.html').write_text(''.join(body),encoding='utf8')
assert len(list(dest.glob('*.wav')))==2160
