from score import *
def collect():
    langs=['en','hi','hi-en'];s=rows('recording_predictions')
    def subset(l,c):
        return [r for r in s if r['lang']==l and r['condition']==c]
    # Cluster-normalized broad panel contrast, paired by foreground in the supplementary test.
    rng=np.random.default_rng(810);out=[]
    for l in langs:
        for c in ['original','cafe','speech']+(['en_speech'] if l=='en' else []):
            a=subset(l,c)
            for m in modes[:-1]:
                for ax,key in [('source','source'),('length','length'),('speed','speed')]:
                    for level in sorted(set(r[key] for r in a)):
                        b=[r for r in a if r[key]==level]
                        t=Counter()
                        for r in b:t.update(r['results'][m]['normalized'])
                        out.append(dict(lang=l,c=c,axis=ax,level=level,mode=m,n=len(b),words=t['W'],wer=100*t['WE']/t['W'],cer=100*t['CE']/t['C'],sub=100*t['S']/t['W'],delete=100*t['D']/t['W'],insert=100*t['I']/t['W']))
    write('slices.csv',out)
    a=subset('en','speech');b=subset('en','en_speech')
    assert [r['id'] for r in a]==[r['id'] for r in b]
    idx=rng.integers(len(a),size=(5000,len(a)))
    controls=[]
    for m in modes[:-1]:
        for k,den in [('WE','W'),('CE','C')]:
            mat=np.array([(x['results'][m]['normalized'][k],y['results'][m]['normalized'][k],x['results'][m]['normalized'][den]) for x,y in zip(a,b)])
            z=mat[idx].sum(1);v=mat.sum(0)
            lo,hi=np.percentile(100*(z[:,1]-z[:,0])/z[:,2],[2.5,97.5])
            controls.append(dict(mode=m,metric=k,hindi_bg=100*v[0]/v[2],english_bg=100*v[1]/v[2],delta=100*(v[1]-v[0])/v[2],lo=lo,hi=hi))
    write('interference_control.csv',controls)
    # Recompute assignment, source provenance and PCM identity independently.
    seen=set()
    for trial in ['','control/','isolated/']:
        if not (D/trial/'panel.jsonl').exists():continue
        with (D/trial/'audio.f32').open('rb') as f:
            for r in rows(trial+'panel'):
                assert f.tell()==r['offset']
                y=np.frombuffer(f.read(r['n']*4),dtype='<f4')
                assert np.isfinite(y).all() and hashlib.sha256(y.tobytes()).hexdigest()==r['pcm']
                if trial!='isolated/':
                    assert r['pcm'] not in seen
                    seen.add(r['pcm'])
                else:assert r['pcm'] in seen
            assert not f.read(1)
    assert len(seen)==360
    for p,h in [('reports/model2_v5_averaged_qualification/model2_v5_avg_36200_36450_50_50.ckpt','bc27db348983537212610d93a23f3cc564fec4efd14fc4b7b16ca8afc5818e7a'),('tokenizers/cp_test4_v1.json','31b9e2af4b8429e2aaa4bc59a144ac6c1c9064f2bf6b87e936877372aab338c7'),('data/manifests/model2_v5_train_manual_filtered.jsonl','0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520')]:
        assert hashlib.sha256((D.parents[1]/p).read_bytes()).hexdigest()==h
    print('Verified 360 views, V5 average, tokenizer and original manifest')
if __name__=='__main__':collect()
