"""Build private Kaggle-only bounded step 50. No credentials in payload."""
import base64,io,json,zipfile,hashlib
from pathlib import Path
dest=Path('hf_access_test/kaggle50')
dest.mkdir(exist_ok=True)
root=Path('hf_access_test/finetune_v1')
assert not list(root.glob('*.ckpt'))
report=Path('reports/phase1')
meta=json.loads((report/'prepared_v1.json').read_text())
assert hashlib.sha256((root/'pilot.jsonl').read_bytes()).hexdigest()==meta['hashes']['pilot.jsonl']
source=Path('scripts/v5_candidate_run.py').read_text(encoding='utf-8-sig')
source=source.replace("for name,h in info['hashes'].items():assert sha(base/name)==h","for name in ['pilot.pcm','pilot.jsonl']:assert sha(base/name)==info['hashes'][name]")
source=source.replace("parts=eng.initialize('cuda')","eng.INIT=Path('u036200_ctx8.ckpt');eng.OLD=Path('final_u036200.ckpt')\n    assert args.train_to==50 and Path('/kaggle/working').exists()\n    parts=eng.initialize('cuda')")
source=source.replace('    snapshot(parts,dest,plan)', '''    snapshot(parts,dest,plan)
    original=weights(m)
    reload(parts,dest,plan)
    assert original==weights(m) and state['update']==36250
    import shutil
    shutil.copyfile(dest,Path('/kaggle/working')/dest.name)
    print('CHECKPOINT',sha(dest),state['update'],state['hours_seen'],flush=True)''')
compile(source,'candidate','exec')
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_LZMA) as z:
    for p in list(Path('src').rglob('*.py'))+[Path(n) for n in ['scripts/v5_p250_preflight.py','scripts/v5_r1_data.py','scripts/m2_cleanup_proposal.py','configs/model2_v5_q2.yaml','tokenizers/cp_test4_v1.json','src/models/zipformer2/LICENSE','reports/phase1/pilot_preflight.json','reports/phase1/prepared_v1.json','hf_access_test/finetune_v1/pilot.jsonl']]:
        if p.name=='pilot.jsonl':
            z.writestr(p.as_posix(),''.join(json.dumps(dict(json.loads(line),digest=''),ensure_ascii=False)+'\n' for line in p.read_text(encoding='utf8').splitlines()))
        else:z.write(p,p.as_posix())
    z.writestr('scripts/__init__.py','')
    z.writestr('scripts/v5_candidate_run.py',source)
template=Path('kaggle/v5_p250_kernel.py').read_text(encoding='utf-8-sig')
code=template[:template.index("    plan=root/")].replace("torch.cuda.device_count()==2 and all('T4' in torch.cuda.get_device_name(i) for i in range(2))","torch.cuda.is_available()").replace('PAYLOAD',base64.b64encode(buf.getvalue()).decode())
code+="""
    work=root/'hf_access_test/finetune_v1'
    clips=[json.loads(x) for x in (work/'pilot.jsonl').read_text().splitlines()]
    by={d['id']:d for d in clips}
    assert len(by)==len(clips)==7200
"""
code+=template[template.index("    repo="):template.index("                by[k]['digest']=")]
code+="""
                by[k]['digest']=hashlib.blake2b(b,digest_size=16).hexdigest()
                found[k]=b
        return found
    seen=set()
    with (work/'pilot.pcm').open('xb') as pcm,ThreadPoolExecutor(4) as pool:
        for j,found in enumerate(pool.map(fetch,files)):
            for k,b in found.items():
                assert k not in seen
                pcm.seek(2*by[k]['offset']);pcm.write(b);seen.add(k)
            if j%5==0:print('Verified shards',j+1,len(seen),flush=True)
    assert seen==set(by)
    (work/'pilot.jsonl').write_bytes(''.join(json.dumps(d,ensure_ascii=False)+'\\r\\n' for d in clips).encode())
    print('PCM slices verified',len(seen),flush=True)
    subprocess.run([sys.executable,'-m','scripts.v5_candidate_run','--train-to','50'],cwd=root,check=True,env={**os.environ,'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'2'})
    print('PILOT50_COMPLETE',flush=True)
"""
compile(code,'kaggle','exec')
nb=json.loads(Path('kaggle/build_v5/p250/pilot.ipynb').read_text())
assert len(nb['cells'])==1
nb['cells'][0].update(source=code.splitlines(True),outputs=[])
(dest/'pilot.ipynb').write_text(json.dumps(nb))
m=json.loads(Path('kaggle/build_v5/p250/kernel-metadata.json').read_text())
m.update(id='srashtiagrawal0810/stt60db-v5-clean50',title='stt60db-v5-clean50')
assert m['is_private'] and m['enable_gpu']
(dest/'kernel-metadata.json').write_text(json.dumps(m))
print(len(code))
