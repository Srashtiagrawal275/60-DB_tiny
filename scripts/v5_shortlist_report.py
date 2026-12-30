"""Score every kept row and publish a local listening queue."""
from v5_shortlist_audio import *
from m2_cleanup_proposal import DEV,LAT,EN_MAP,text_norm
from collections import Counter,defaultdict
from html import escape
import csv,random,re,wave,difflib
from pathlib import Path
cats=['Transcript','Audio','Language','Spelling','Source','Control']
seed=20261220
def score(d,m,b):
    t=d.get('text_norm') or ''; w=t.split(); n=len(w); s=d['source']; l=d['language']
    sec=m['seconds']; rate=n/sec; cps=sum(map(len,w))/sec
    pts=[0]*5; notes=[]; flags=[]
    def add(j,p,key,msg):
        pts[j]=max(pts[j],p);flags.append(key);notes.append(msg)
    if not w:add(0,30,'Empty','Missing target')
    if rate>4.6 or cps>22:
        add(0,min(30,round(18*max(rate/4.6,cps/22))),'Fast',f'{rate:.2f} words/s, {cps:.1f} nonspace characters/s')
    if w and rate<.9 and cps<5 and sec>=4 and m['silence_pct']<30 and b['act']>.55:
        add(0,15,'Sparse active audio',f'{n} words in {sec:.2f}s, activity {b["act"]:.0%}')
    for k in (4,3,2,1):
        hit=next((i for i in range(n-2*k+1) if w[i:i+k]==w[i+k:i+2*k]),None)
        if hit is not None:
            add(0,4 if k==1 else 12+3*k,'Repeat',f'Repeated { " ".join(w[hit:hit+k]) }');break
    if re.search(r"[^a-zA-Z\u0900-\u097f ']|(.)\1{3}|(?:^| )\x27(?: |$)|  ",t):
        add(0,7,'Formatting','Unusual target character, run or isolated quote')
    raw=d.get('raw_text') or ''
    if re.search(r'[-…]$|\.{3}$',raw.strip()) or (n>=5 and w[-1] in 'the of and or to a और कि का के की'.split()):
        add(0,9,'Fragment','Possible unfinished ending '+(raw[-24:] if raw else t[-24:]))
    if n>=5 and sum(len(v)==1 for v in w)>n*.6:add(0,8,'Initials','Majority single-character tokens')
    if pts[0] and (b['extra_words_in_transcript'] or b['speech_missing_from_transcript']):
        pts[0]=min(30,pts[0]+3);flags.append('CTC discrepancy')
        notes.append('CTC suggests '+('extra target words' if b['extra_words_in_transcript'] else 'untranscribed speech')+f' (length ratio {b["len_ratio"]})')
    if b.get('tail'):
        flags.append('CTC edge gap')
        notes.append(b['tail']+' (unscored CTC comparison)')
    for side,amp in [('start','first'),('end','last')]:
        db=m[side+'_db']; jump=m[amp]
        if db>m['p90_db']-6 and db>-48 or jump>.08:
            special=(side=='start' and s=='en_nptel') or (side=='end' and s=='hien_mucs_v1' and l=='hi-en') or s=='hi_shrutilipi_v1'
            p=15 if jump>.15 else 11 if jump>.06 else 5 if jump>.015 else 2
            add(4 if special else 1,p,side,f'{side} {db} dBFS vs P90 {m["p90_db"]}, endpoint {jump}')
    rail=m['rail_pct']
    if rail>.1:add(1,min(25,round(15+rail*4)),'Saturation',f'{rail}% near full scale, possible distortion')
    if m['rms_dbfs']< -38 or m['rms_dbfs']> -8:add(1,12,'Level',f'RMS {m["rms_dbfs"]} dBFS')
    if m['silence_pct']>65:add(1,14,'Silence',f'{m["silence_pct"]}% quiet frames')
    if 0<b['snr']<13:add(1,13,'Low contrast',f'Energy spread {b["snr"]} dB')
    a=[v for v in w if LAT.search(v)]; h=sum(bool(DEV.search(v)) for v in w)
    roman=set(a)&set('hai hain nahi mujhe aap kya yeh aur mein mera hum karna kaise se bhi ko ki liye toh'.split())
    if l=='hi' and a:add(2,min(20,4*len(a)),'Latin in Hindi','Check names vs switching: '+' '.join(a))
    if l=='en' and (h or len(roman)>=2):add(2,18,'Hindi cues','Hindi cues '+str(h)+' Devanagari tokens '+' '.join(sorted(roman)))
    if l=='hi-en' and n and (not a or not h) and not (roman and len(a)>len(roman)):
        add(2,12,'Single script','Limited switch evidence, check spoken mix')
    if any(DEV.search(v) for v in a):add(2,14,'Joined scripts','Joined scripts '+' '.join(v for v in a if DEV.search(v)))
    if s=='hien_mucs_v1' and d['language_orig']=='en' and l=='hi-en' and h<=2:
        add(2,9,'Relabel',f'MUCS en to hi-en, {h} Devanagari token(s)')
    if l=='en' and s=='hien_mucs_v1' and n<=3:add(2,4,'Short MUCS','Short MUCS English segment, verify spoken context')
    orig=d['text_orig']; tags=[]
    for x,y in zip(orig.split(),w):
        if x!=y:
            tag='UK' if x in EN_MAP else 'Nasal' if 'ं' in x or 'ँ' in x else 'Other'
            tags.append(tag);add(3,5 if tag!='Other' else 9,tag,x+' → '+y)
        if x in ('हंस','हँस','बांध','बाँध','अंगना','अँगना','tire','meter','program','check'):
            tag='Meaning' if DEV.search(x) else 'Ambiguous'
            tags.append(tag);add(3,10 if tag=='Meaning' else 6,tag,'Check sense of '+x)
    if text_norm(orig)!=t:add(3,10,'Policy difference','Differs from project normalization')
    return dict(zip([c+"_points" for c in cats],pts),risk_score=sum(pts),risk_category=', '.join(c for c,p in zip(cats,pts) if p) or 'No flags',reason=' | '.join(dict.fromkeys(notes)) or 'Seeded zero-score reference',flags=','.join(dict.fromkeys(flags)),words=n,wps=round(rate,3),cps=round(cps,3),latin_tokens=len(a),dev_tokens=h,roman_cues=' '.join(sorted(roman)))
F=R/'model2_v5_all_scores.csv'
def compute():
    audio={r['id']:r for r in jl(R/'v5_audio.jsonl')}
    assert len(audio)==181525
    audit={r['id']:{k:r[k] for k in ('snr','act','len_ratio','extra_words_in_transcript','speech_missing_from_transcript','sec')} for r in jl(A)}
    scan=CL.parent/'label_scan/scan.jsonl'
    assert sha(scan)==json.loads((CL.parent/'listening_validation/sample_summary.json').read_text())['inputs_sha256_unchanged'][str(scan)]
    for z in jl(scan):
        if z['id'] not in audio or z['source'] not in ('hien_mucs_v1','en_nptel'):continue
        ref,hyp=z['ref'].split(),z['hyp'].split()
        if 3<=len(hyp)<len(ref):
            if z['source']=='hien_mucs_v1' and ref[:len(hyp)]==hyp:
                audit[z['id']]['tail']='Target continues after exact CTC prefix by '+' '.join(ref[len(hyp):])
            if z['source']=='en_nptel' and ref[-len(hyp):]==hyp:
                audit[z['id']]['tail']='Target begins before exact CTC suffix by '+' '.join(ref[:-len(hyp)])
    with F.open('w',encoding='utf-8-sig',newline='') as f:
        for i,d in enumerate(jl(P)):
            k=d['id'];m=audio.pop(k);b=audit.pop(k)
            assert abs(m['seconds']-b['sec'])<.002 and d['n']==round(m['seconds']*SR)
            r=dict(clip_id=k,source=d['source'],language=d['language'],speaker=d['group'] or 'unknown',duration=m['seconds'],**score(d,m,b))
            r.update({u:v for u,v in m.items() if u not in ('seconds','id')})
            r.update(ctc_extra=b['extra_words_in_transcript'],ctc_missing=b['speech_missing_from_transcript'],noise_spread_db=b['snr'] or 'unknown',activity=b['act'] if b['snr'] else 'unknown')
            if not i:writer=csv.DictWriter(f,r);writer.writeheader()
            writer.writerow(r)
    assert not audio and sha(P)==json.loads((CL.parent/'listening_validation/sample_summary.json').read_text())['inputs_sha256_unchanged'][str(P)]
def select():
    rng=random.Random(seed);pools=defaultdict(list);counts=defaultdict(Counter);issues=Counter()
    with F.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            k=r['clip_id'];s=r['source'];v=int(r['risk_score']);flags=r['flags'].split(',') if r['flags'] else []
            issues.update(flags)
            for g in ('All',s,r['language']):
                c=counts[g];c['N']+=1;c['seconds']+=float(r['duration']);c['sum']+=v
                c['0' if not v else '1–9' if v<10 else '10–19' if v<20 else '20–29' if v<30 else '30+']+=1
                c['20+']+=v>=20
                for cat in cats[:-1]:c[cat]+=int(r[cat+"_points"])>0
            if not v and not flags:pools['Control',s].append((rng.random(),0,k))
            for cat in cats[:-1]:
                p=int(r[cat+"_points"])
                if p:
                    pools[cat,s].append((p,v,k))
                    for flag in flags:
                        if flag in ['CTC edge gap','UK','Nasal','Meaning','Ambiguous','Relabel','Short MUCS','Joined scripts','Saturation','Fast','Repeat','Sparse active audio','CTC discrepancy','Silence','Low contrast']:
                            pools[cat,flag].append((p,v,k))
    for pool in pools.values():pool.sort(reverse=True)
    ids={k for pool in pools.values() for _,_,k in pool[:100]}
    data={d['id']:d for d in jl(P) if d['id'] in ids}
    with F.open(encoding='utf-8-sig',newline='') as f:metrics={r['clip_id']:r for r in csv.DictReader(f) if r['clip_id'] in ids}
    chosen=[];groups=set();texts=[];envs=[];digests=set();used=Counter()
    sources=sorted({d['source'] for d in data.values()})
    def pick(cat,target=None):
        pool=pools[cat,target][:100] if target else sorted([row for s in sources for row in pools[cat,s][:100]],reverse=True)
        for p,v,k in pool:
            d=data[k];r=metrics[k];t=d['text_norm'];g=d['group'];s=d['source']
            if g in groups or r['digest'] in digests or used[cat,s]>=(5 if cat=="Language" else 3):continue
            if any(difflib.SequenceMatcher(None,t,z,autojunk=False).ratio()>.82 for z in texts):continue
            with open(path(d),'rb') as f:f.seek(2*d['offset']);x=f.read(2*d['n'])
            assert hashlib.blake2b(x,digest_size=16).hexdigest()==r['digest']
            a=np.frombuffer(x,'<i2').astype(float)
            e=np.array([np.sqrt(np.mean(z*z)) for z in np.array_split(a,100)])
            if any(abs(len(a)/n-1)<.06 and np.corrcoef(e,z)[0,1]>.94 for n,z in envs):continue
            envs.append((len(a),e));groups.add(g);texts.append(t);digests.add(r['digest']);used[cat,s]+=1
            chosen.append((dict(bucket=cat,**r,original_audio_path=d.get('audio_src') or path(d),pcm_path=path(d),offset_samples=d['offset'],samples=d['n'],raw_text=d.get('raw_text'),original_transcript=d['text_orig'],normalized_transcript=t,original_language=d['language_orig'],input_hz=d.get('sr_in') or 'unknown'),x))
            return True
        return False
    plan={'Spelling':['Meaning','UK','Nasal','Ambiguous'],'Language':['Relabel','Short MUCS','Joined scripts','hi_cv27','Relabel','hi_cv27',None,None],
    'Source':['hi_shrutilipi_v1','en_nptel','hien_mucs_v1','en_nptel','CTC edge gap'],
    'Transcript':['Fast','Repeat','Sparse active audio','hien_mucs_v1','en_nptel','hi_kathbath','en_nisp',None,None,None],
    'Audio':['Saturation','Silence','Low contrast','hi_shrutilipi_v1',None,None,None,None],
    'Control':['vaani_hi','vaani_en','vaani_hi-en','en_cv21_india','hi_kathbath']}
    for cat,targets in plan.items():
        for target in targets:
            if not pick(cat,target) and not pick(cat):print('short',cat)
    chosen.sort(key=lambda z:-int(z[0]['risk_score']))
    return chosen,counts,issues

def publish(chosen,counts,issues):
    folder=R/'v5_review_audio';folder.mkdir(exist_ok=True)
    name='model2_v5_clip_shortlist'
    page="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Model 2 V5 listening queue</title>
<style>body{background:#eff4f3;color:#172e37;font:17px/1.55 system-ui;margin:auto;max-width:840px;padding:20px}article{background:white;border-radius:14px;padding:22px;margin:16px 0;border-left:5px solid #28786e;overflow-wrap:anywhere}audio{width:100%}small,summary{color:#34655e}summary{cursor:pointer}p{font-size:20px}nav{position:sticky;top:0;padding:10px;background:#eff4f3}a{color:#174765}article{scroll-margin-top:70px}</style>
<h1>Model 2 V5 · Listening queue</h1>Listen for missing words at either edge, then compare the two targets. Expand the evidence after listening. No decisions are saved.
<nav>Jump to """+' '.join(f'<a href="#r{i}">{i:02}</a>' for i in range(1,len(chosen)+1,5))+'</nav>'
    c=counts['All'];sec=sum(float(r['duration']) for r,x in chosen)
    doc=['# Model 2 V5 automated clip shortlist','',f'**Human review pending.** [Play {len(chosen)} clips](../reports/{name}.html) in order ({sec/60:.1f} minutes). [Review CSV](../reports/{name}.csv) · [All scores](../reports/model2_v5_all_scores.csv).','',
    f'Inspected {c["N"]:,} unique clips, {c["seconds"]/3600:.6f} hours by sample count. The candidate at `{P.relative_to(ROOT).as_posix()}` matches the prior listening summary SHA-256 `{sha(P)}`. The project has no recorded human approval for this candidate. The earlier 598 MUCS review candidates have zero ID overlap. No excluded rows or additional corpora were sampled.','',
    '## Risk distribution','', 'Bands are descriptive. The 20+ column overlaps the two highest bands. Category counts overlap each other. Source rows include all languages for that source.','',
    '|Group|Clips|Hours|Mean|0|1–9|10–19|20–29|30+|20+ share|Text|Audio|Language|Spelling|Source|','|---|'+'---:|'*14]
    for g in ['All','hi','en','hi-en']+sorted(set(counts)-{'All','hi','en','hi-en'},key=lambda g:-counts[g]['20+']/counts[g]['N']):
        a=counts[g];n=a['N']
        doc.append('|'+ '|'.join(map(str,[g,n,round(a['seconds']/3600,2),round(a['sum']/n,2),*[a[k] for k in ['0','1–9','10–19','20–29','30+']],f'{a["20+"]/n:.2%}',*[a[k] for k in cats[:-1]]]))+'|')
    doc+=['','## Recurring signals','', 'Each count is clips with the signal. Multiple signals can occur together. Spelling changes and energetic boundaries are review cues, including many legitimate cases.','']+[f'- {key} ({v:,})' for key,v in issues.most_common()]
    doc+=['','## How to interpret the scores','',
    'Sum of five capped components. Within a component only the strongest cue counts, except for up to three corroborating CTC points. The score is a listening priority, with no calibrated probability or automatic decision.','',
    '- Transcript (30) checks empty targets, >4.6 words/s or >22 nonspace characters/s, sparse text (<0.9 words/s and <5 characters/s over ≥4 seconds with >55% activity and <30% silence), adjacent repetitions, character runs, formatting and fragment endings. Earlier CTC word gaps can only supplement an independent text flag. Exact model prefixes (MUCS) or suffixes (NPTEL) of ?3 words with a longer target are recorded separately without points. A model can omit real words. Rates depend on script and speech style.',
    '- Audio (25) checks RMS outside −38 to −8 dBFS, >65% quiet 10 ms frames below −50 dBFS, >0.1% samples above 0.999 magnitude, low live-frame energy spread (<13 dB) and boundary energy. Spread and activity come from the checksum-verified earlier audit (95th minus 10th percentile live frame energy). Zero spread is unknown. Saturation is a distortion proxy. Other distortion and actual background SNR remain unknown.',
    '- Source (15) exclusively receives Shrutilipi edges, NPTEL starts and MUCS Hinglish endings. Other edges go to audio. An edge triggers when the loudest 10 ms in the outer 30 ms exceeds both −48 dBFS and P90 minus 6 dB, or the absolute endpoint exceeds 0.08. Magnitude determines severity. A loud endpoint can be intact speech.',
    '- Language (20) checks Hindi with Latin terms, English with Devanagari or multiple Roman Hindi cues, mixed targets with weak switch evidence, joined scripts and borderline MUCS labels. Names, loans and technical terms are plausible. Spoken language remains unverified.',
    '- Spelling (10) compares existing targets with the project normalizer and highlights changed words, ambiguous English terms and nasal contrasts such as हंस (swan) versus हँस (laugh). No text was rewritten. UK and Nasal counts indicate changes, not mistakes.',
    '', '## Selection and provenance','',
    'Run `python scripts/v5_shortlist_audio.py` then `python scripts/v5_shortlist_report.py` from the project root. The first pass reads signed 16-bit packed PCM. Rate and channels are the project format (16 kHz mono). Original container channels are unknown. The WAVs preserve each selected training slice byte for byte. Where audio_src is absent the original audio path points to the pack. The CSV retains the available source locator, pack offset, raw text, pre-cleanup target and normalized target. Group is the speaker proxy, including NPTEL courses and Shrutilipi shards.',
    '', 'The fixed plan in select() first reserves spelling contrasts, language cases and source boundaries, then transcript and audio examples. Within source or signal pools, rank by component, total, then ID descending. Check the first 100 per pool, falling back to the category. Limit each source to three per bucket (five for language). Require unique groups and PCM hashes, reject text similarity >0.82 and similar-duration envelopes with correlation >0.94. These filters cannot exclude all near duplicates. Seed 20261220 assigns random ranks to zero-score rows in manifest order for controls across Vaani, Common Voice and Kathbath. Controls are unverified. The targeted sample cannot estimate error prevalence.',
    '', ' · '.join(f'{k} {v}' for k,v in Counter(r['bucket'] for r,x in chosen).items()),'','## Listening order','','|#|Clip|Source / language|Seconds|Primary|Score|Evidence|','|---|---|---|---:|---|---:|---|']
    with (R/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as out:
        for i,(r,x) in enumerate(chosen,1):
            rel=f'v5_review_audio/{i:02}.wav'
            with wave.open(str(R/rel),'wb') as f:f.setparams((1,2,SR,0,'NONE','NONE'));f.writeframes(x)
            with wave.open(str(R/rel),'rb') as f:assert f.readframes(f.getnframes())==x
            row=dict(order=i,playback=rel,**r)
            if i==1:writer=csv.DictWriter(out,row);writer.writeheader()
            writer.writerow(row)
            label=f'{r["source"]} / {r["language"]}'
            doc.append(f'|[{i}](../reports/{rel})|`{r["clip_id"]}`|{label}|{r["duration"]}|{r["bucket"]}|{r["risk_score"]}|'+r['reason'].replace('|',' · ').replace('\n',' ')+'|')
            page+=f'<article id=r{i}><b>{i:02} · {escape(label)}</b> · {r["duration"]} s<br><small>{escape(r["clip_id"])}</small><audio controls preload=none src="{rel}"></audio><small>Original target</small><p>{escape(r["original_transcript"])}</p><small>Normalized target</small><p>{escape(r["normalized_transcript"])}</p><details><summary>Review evidence</summary>{r["bucket"]} · {r["risk_score"]}/100 · {r["risk_category"]}<br>{escape(r["reason"])}</details></article>'
    (R/(name+'.html')).write_text(page+'<script>document.addEventListener("play",e=>document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()}),true)</script>',encoding='utf8')
    (ROOT/'docs/MODEL2_V5_AUTOMATED_CLIP_SHORTLIST.md').write_text('\n'.join(doc)+'\n',encoding='utf8')
if __name__=='__main__':
    compute()
    publish(*select())

