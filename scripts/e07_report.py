from e07_stats import *
def summary():
    def load(file):
        with (out/file).open(encoding='utf8') as f:return list(csv.DictReader(f))
    metrics=load('metrics.csv')
    effects=load('effects.csv')
    times=load('timing.csv')
    paced=list(map(json.loads,(out/'paced.jsonl').read_text().splitlines()))
    assert len(paced)==144
    ids={r['i'] for r in paced}
    assert len(ids)==24
    lines=[]
    def add(*s):lines.extend(s)
    add('# E07 · V5 bounded convolution results','',
        'A is unchanged streaming beam. B restores convolution input across both boundaries and keeps the learned chunk scales. C keeps the original block input and replaces the edge multiplier with one. D combines both changes. Numbers in names give additional milliseconds. A and C use zero. Negative differences favor the candidate. All error rates are percentages. Confidence intervals are paired 95% group bootstrap estimates with 5,000 draws, without multiplicity adjustment.','')
    add('## Wall-clock replay','',
        '24 matched clips per configuration, four per language and speed cell. One thread per replay, laptop shared with the accuracy jobs. Times in ms. First partial starts at audio onset. Final delay starts at the end of the waveform. No endpoint detector or device I/O included. CPU RTF uses process CPU time. RSS is the maximum sampled whole-process working set, including libraries.','',
        '| Mode | First p50 | First p95 | Final p50 | Final p95 | CPU RTF | RSS MiB |',
        '|---|---:|---:|---:|---:|---:|---:|')
    for name in names:
        a=[r for r in paced if r['name']==name]
        assert len(a)==24 and {r['i'] for r in a}==ids
        full=[json.loads(x) for x in (out/(name+'.jsonl')).read_text().splitlines()]
        assert all(r['hyp']==full[r['i']]['hyp'] for r in a)
        x,y=np.percentile([r['first'] for r in a if r['first']!=None],[50,95])*1000
        g,h=np.percentile([r['final'] for r in a],[50,95])*1000
        rtf=sum(r['cpu'] for r in a)/sum(r['seconds'] for r in a)
        rss=max(r['rss'] for r in a)/2**20
        add(f'| {name} | {x:.0f} | {y:.0f} | {g:.0f} | {h:.0f} | {rtf:.3f} | {rss:.0f} |')
    add('',f"Parity checks passed on {sum(int(r['parity']) for r in times)} sampled streams against full-wave front-end replay. Paced output matched the fast replay on all 144 runs. See timing.csv for panel-specific queue simulations and counts of clips with no partial.",'')
    for panel,label in [('matched','E06 VAANI original'),('original','E05 original'),('speech','E05 competing speech at 10 dB')]:
        add('## '+label,'','| Mode | WER | Change [95% CI] | CER | S | D | I |','|---|---:|---:|---:|---:|---:|---:|')
        for r in metrics:
            if r['panel']==panel and r['language']==r['rate']=='all':
                add('| {} | {:.2f} | {:+.2f} [{:+.2f}, {:+.2f}] | {:.2f} | {} | {} | {} |'.format(r['name'],*[float(r[k]) for k in ['wer','delta_wer','lo','hi','cer']],r['S'],r['D'],r['I']))
        add('','Each cell below gives WER / CER. Fast uses at least 3.5 reference words per second, including silence.','',
            '| Slice | Clips | '+' | '.join(names)+' |','|---|---:|'+'---:|'*len(names))
        for lang,rate in [('en','all'),('hi','all'),('hi-en','all'),('all','normal'),('all','fast'),('en','fast'),('hi','fast'),('hi-en','fast')]:
            a=[r for r in metrics if (r['panel'],r['language'],r['rate'])==(panel,lang,rate)]
            if a:add('| '+lang+' '+rate+' | '+a[0]['n']+' | '+' | '.join('%.2f / %.2f'%(float(r['wer']),float(r['cer'])) for r in a)+' |')
        add('','| Effect on WER | Extra ms | Change | 95% CI |','|---|---:|---:|---:|')
        for r in effects:
            if r['panel']==panel and r['language']==r['rate']=='all':
                add('| {} | {} | {:+.2f} | [{:+.2f}, {:+.2f}] |'.format(r['effect'],r['ms'],*[float(r[k]) for k in ['delta','lo','hi']]))
        add('')
    (out/'RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':summary()
