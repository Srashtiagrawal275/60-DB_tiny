from pathlib import Path
import io,base64,json,zipfile,hashlib
root=Path(__file__).resolve().parents[1];dest=root/'kaggle/build_v5/p250';dest.mkdir(exist_ok=True)
data=root/'reports/model2_v5_pilot250'
assert len(json.loads((data/'rnnt_only.json').read_text()))==135
assert len(json.loads((data/'preflight.json').read_text())['unicode_ids'])==14
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_LZMA) as z:
    for p in list((root/'src').rglob('*.py'))+[root/n for n in ['scripts/v5_p250_device.py','scripts/v5_p250_preflight.py','scripts/v5_r1_data.py','scripts/m2_cleanup_proposal.py','configs/model2_v5_q2.yaml','tokenizers/cp_test4_v1.json','src/models/zipformer2/LICENSE']]:
        z.write(p,p.relative_to(root).as_posix())
    z.writestr('scripts/__init__.py','')
    def compact(d):
        d['digest']=''
        return json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n'
    z.writestr('selection.jsonl',''.join(compact(json.loads(x)) for x in (data/'pilot.jsonl').read_text(encoding='utf8').splitlines()))
code=(root/'kaggle/v5_p250_kernel.py').read_text(encoding='utf-8-sig').replace('PAYLOAD',base64.b64encode(buf.getvalue()).decode())
compile(code,'pilot','exec')
nb=dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(True))],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},nbformat=4,nbformat_minor=4)
(dest/'pilot.ipynb').write_text(json.dumps(nb))
u='srashtiagrawal0810';name='stt60db-v5-pilot250'
(dest/'kernel-metadata.json').write_text(json.dumps(dict(id=u+'/'+name,title=name,code_file='pilot.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_internet=True,dataset_sources=[u+'/stt60db-v5-q2-inputs',u+'/stt60db-hfkey'],competition_sources=[],kernel_sources=[]),indent=2))
print(len(code))
