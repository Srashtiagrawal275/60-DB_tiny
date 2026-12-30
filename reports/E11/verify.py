from arms import *
for a in ['control','capacity','memory']:
 m=Test(a)
 state=torch.load(D/(a+'.pt'),map_location='cpu',weights_only=True)
 assert set(state)=={n for n,p in m.named_parameters() if p.requires_grad}
 assert not m.load_state_dict(state,strict=False).unexpected_keys
 assert all(torch.isfinite(x).all() for x in state.values())
 print(a,m.arm,'OK')
for path in D.glob('*.jsonl'):assert len(list(read(path)))==240
with (D/'checksums.txt').open('w') as f:
 for p in sorted(D.iterdir()):
    if p.is_file() and p.name!='checksums.txt': print(hashlib.sha256(p.read_bytes()).hexdigest(),p.name,file=f)
