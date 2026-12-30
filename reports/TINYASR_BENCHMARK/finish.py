from score import *
def csvrows(n):
    with (D/(n+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def timing():
    sets={}
    cold=set()
    meta={r['uid']:r for r in rows('isolated/panel')}
    for m in modes[:-1]:
        sets[m]={}
        for stem in ([m] if m in modes[:2] else [m+'_en',m+'_hi']):
            a=rows('isolated/'+stem)
            cold.add(a[0]['uid'])
            sets[m].update({r['uid']:r for r in a})
        assert sets[m].keys()==meta.keys()
    a=[]
    for m,s in sets.items():
        for l in ['all','en','hi','hi-en']:
            u=[i for i in meta if i not in cold and (l=='all' or l==meta[i]['lang'])]
            sec=sum(meta[i]['n']/16000 for i in u)
            v=dict(mode=m,lang=l,n=len(u),seconds=sec,rtf=sum(s[i]['elapsed'] for i in u)/sec,cpu_rtf=sum(s[i]['cpu'] for i in u)/sec)
            for k in ['elapsed','first','final']:
                x=[1000*s[i][k] for i in u if s[i][k]!=None]
                v[k+'_n']=len(x)
                for p in [50,95]:v[k+str(p)]=np.percentile(x,p) if x else ''
            a.append(v)
    write('isolated/matched.csv',a)
    lines=['## Sequential CPU replay','','Same warm clips after excluding cold IDs '+', '.join(sorted(cold))+'. Wall and process CPU factors below 1 mean faster than audio on aggregate. Milliseconds are medians / 95th percentiles. First and lag simulate real-time packet arrival. A file result has no streaming lag. See reproducibility.md for definitions.','','| Mode | Warm n | Wall RTF | CPU RTF | Compute ms | First n | First ms | Lag ms |','|---|---:|---:|---:|---|---:|---|---|']
    for v in a:
        if v['lang']!='all':continue
        def duo(k):return '—' if not v[k+'_n'] else f"{v[k+'50']:.0f} / {v[k+'95']:.0f}"
        lines.append(f"| {v['mode']} | {v['n']} | {v['rtf']:.3f} | {v['cpu_rtf']:.3f} | {duo('elapsed')} | {v['first_n']} | {duo('first')} | {duo('final') if v['mode'] not in ('file','file1') else '—'} |")
    lines+=['','| Worker | Load ms | First decode ms | Loaded MiB | Peak MiB |','|---|---:|---:|---:|---:|']
    for r in csvrows('isolated/cpu_benchmark'):
        if r['warm_lang']=='all':lines.append('| '+r['run']+' | '+' | '.join(f'{float(r[k]):.1f}' for k in ['load_ms','first_infer_ms','loaded_mib','peak_process_mib'])+' |')
    main={r['uid']:r for r in rows('recording_predictions')}
    lines+=['','Exact raw agreement between the sequential replay and the original 24 accuracy outputs per mode was '+', '.join(f"{m} {sum(s[i]['hyp']==main[i]['results'][m]['hyp'] for i in meta)}/24" for m,s in sets.items())+'. This tests repeatability. It does not establish offline parity. Cold costs use each worker’s own first utterance, so durations differ.']
    return lines
def tables():
    a=csvrows('accuracy_results');p=csvrows('paired')
    lines=['## Paired recognition results','','Normalized word error rate in percent. Last column gives session-final minus V5 beam in percentage points with a paired 95% interval. All views includes only the three main conditions. The extra en_speech row is a separate control. Negative differences favor TinyASR.','','| Group | Condition | Clips | Hours | V5 greedy | V5 beam | Tiny live final | Tiny file 4 | Tiny file 1 | Difference [95%] |','|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for l in ['en','hi','hi-en','supported_pool']:
        for c in ['original','cafe','speech','all_views','en_speech']:
            def hit(r):return r['lang']==l and r['condition']==c and r['axis']=='all' and r['policy']=='normalized'
            b={r['mode']:r for r in a if hit(r)}
            if not b or (c=='en_speech' and l!='en'):continue
            z=next(r for r in p if hit(r) and r['mode']=='live' and r['baseline']=='beam')
            lines.append(f"| {l} | {c} | {z['n']} | {float(z['hours']):.4f} | "+' | '.join(f"{float(b[m]['wer']):.2f}" for m in modes[:-1])+f" | {float(z['delta_wer']):+.2f} [{float(z['lo']):.2f}, {float(z['hi']):.2f}] |")
    lines+=['','### Character errors and scoring sensitivity','','All three main views. Each cell gives normalized CER / raw WER / raw CER in percent. Raw formatting differences count as errors.','','| Group | V5 greedy | V5 beam | Live final | File 4 | File 1 |','|---|---|---|---|---|---|']
    for l in ['en','hi','hi-en']:
        b={(r['mode'],r['policy']):r for r in a if r['lang']==l and r['condition']=='all_views' and r['axis']=='all'}
        lines.append('| '+l+' | '+' | '.join(' / '.join(f'{float(b[m,k][v]):.2f}' for k,v in [('normalized','cer'),('raw','wer'),('raw','cer')]) for m in modes[:-1])+' |')
    return lines
def finish():
    from penalty import penalties
    penalties()
    from script_check import audit
    audit()
    lines=tables()+['']+timing()
    (D/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    for name,extra in [('error_analysis','interpretation')]:
        doc=D/(name+'.md')
        if (D/(extra+'.md')).exists():
            doc.write_text(doc.read_text(encoding='utf8').split('\n## Interpretation\n')[0].rstrip()+'\n\n'+(D/(extra+'.md')).read_text(encoding='utf-8-sig'),encoding='utf8')
    files=[f for f in sorted(D.rglob('*')) if f.is_file() and not any(x in f.parts for x in ['__pycache__','rejected_offsets','SHA256SUMS.txt'])]
    (D/'SHA256SUMS.txt').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.relative_to(D).as_posix()+'\n' for f in files),encoding='utf8')
if __name__=='__main__':finish()


