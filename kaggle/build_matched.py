from pathlib import Path
import io,zipfile,json,base64
dest=Path('hf_access_test/matched/kernel');dest.mkdir(exist_ok=True)
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_LZMA) as z:
    for p in list(Path('src').rglob('*.py'))+[Path(n) for n in ['scripts/v5_matched_arm.py','scripts/v5_p250_device.py','scripts/v5_p250_preflight.py','scripts/v5_r1_data.py','scripts/m2_cleanup_proposal.py','tokenizers/cp_test4_v1.json','src/models/zipformer2/LICENSE']]:
        z.write(p,p.as_posix())
    z.writestr('scripts/__init__.py','')
plan=json.loads(Path('reports/phase1/matched_input.json').read_text())
code=Path('kaggle/matched_kernel.py').read_text(encoding='utf-8-sig').replace('INPUT_HASH',plan['input_hash']).replace('PAYLOAD',base64.b64encode(buf.getvalue()).decode())
compile(code,'job','exec')
nb=json.loads(Path('kaggle/build_v5/p250/pilot.ipynb').read_text())
nb['cells'][0].update(source=code.splitlines(True),outputs=[])
(dest/'pilot.ipynb').write_text(json.dumps(nb))
u='srashtiagrawal0810/'
m=json.loads(Path('kaggle/build_v5/p250/kernel-metadata.json').read_text())
name='stt60db-v5-match36450'
m.update(id=u+name,title=name,enable_internet=False,dataset_sources=[u+'stt60db-v5-q2-inputs',u+'stt60db-matched36450-input'],kernel_sources=[u+'stt60db-v5-pilot250'])
assert m['is_private'] and m['enable_gpu']
(dest/'kernel-metadata.json').write_text(json.dumps(m))
print(len(code))
