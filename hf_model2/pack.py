import torch,hashlib,json,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=root/'hf_model2'/'space'
p.mkdir(exist_ok=True)
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
ck=root/'reports/model2_v5_averaged_qualification/model2_v5_avg_36200_36450_50_50.ckpt'
assert digest(ck)=='bc27db348983537212610d93a23f3cc564fec4efd14fc4b7b16ca8afc5818e7a'
obj=torch.load(ck,map_location='cpu',weights_only=True)
model=p/'model.pt'
torch.save(dict(obj['model']),model)
weights=torch.load(model,map_location='cpu',weights_only=True)
assert set(weights)==set(obj['model']) and all(torch.equal(v,weights[k]) for k,v in obj['model'].items())
tok=root/'tokenizers/cp_test4_v1.json'
assert json.loads(tok.read_text(encoding='utf8'))==obj['tokenizer']
shutil.copyfile(tok,p/'tokenizer.json')
(p/'config.json').write_text(json.dumps(dict(preset=obj['meta']['preset'],source_hash=digest(ck),weights=digest(model),tokenizer=digest(tok)),indent=2))
for path in ['audio/features.py','text/tokenizer.py','streaming/v5_r1.py']+['models/zipformer2/'+name for name in ['__init__.py','asr_model.py','decoder.py','joiner.py','scaling.py','subsampling.py','zipformer.py','PATCHES.md','LICENSE']]:
    out=p/'src'/path
    out.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(root/'src'/path,out)
for folder in ['src','src/audio','src/models','src/text','src/streaming']:(p/folder/'__init__.py').touch()
print(len(weights),model.stat().st_size)
