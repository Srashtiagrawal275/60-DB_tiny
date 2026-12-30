from scripts.v5_r1_data import *
from src.text.v5_p250 import encode,decode,canonical,metrics
from src.training.v5_r1 import INIT,OLD,initialize,K
import random,yaml,os,sys
from src.data.packed import duration_batches
P=R/'model2_v5_pilot250'
CFG=ROOT/'configs/model2_v5_q2.yaml'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def baseline():
    data=[]
    for suffix,name in [('val','v1_val'),('india','v1_cv27_india_dev')]:
        saved=json.loads((R/f'v5_readiness_{suffix}.json').read_text())
        refs={d['id']:d['text'] for d in rows(PD/(name+'.jsonl'))}
        assert len(saved)==len(refs)==len({r['id'] for r in saved})
        assert all(refs[d['id']]==d['ref'] for d in saved)
        data.append(saved)
    return data
def unicode_test(tok,data):
    assert len(tok)==101 and encode(tok,'\u0931')==[80,87] and decode(tok,[80,87])=='\u0931'
    expected={r['id'] for r in csv.DictReader(open(R/'v5_r1_validation_oov.csv',encoding='utf8'))}
    found=[]
    for r in sum(data,[]):
        x=r['ref'];ids=encode(tok,x)
        assert 1 not in ids and decode(tok,ids)==canonical(x),r['id']
        if '\u0931' in x:
            a,b=x.split('\u0931')
            assert ids==tok.encode(a)+[80,87]+tok.encode(b) and decode(tok,ids)==x,r['id']
            found.append(r['id'])
    assert set(found)==expected and len(found)==14
    for x in tok.itos[2:]:
        assert encode(tok,x)==tok.encode(x)
    for n in range(0x900,0x980):
        if n!=0x931:assert encode(tok,chr(n))==tok.encode(chr(n))
    for x in ['(\u0931), \u0931!','\u0915 \u0931 \u092e','a\u0931b','\u0931\u0931']:
        assert canonical(x.replace('\u0931','\u0930\u093c'))==x
    return found

def verify_migration(m,opt,sched,scaler,state,old):
    saved=old['opt'];actual=opt.state_dict()
    assert actual['param_groups']==saved['param_groups']
    wid=next(i for i,p in zip(actual['param_groups'][0]['params'],opt.param_groups[0]['params']) if p is m.decoder.conv.weight)
    assert actual['state'].keys()==saved['state'].keys()
    for i,d in saved['state'].items():
        for k,v in d.items():
            x=actual['state'][i][k]
            if i==wid and k in ['delta','exp_avg_sq']:
                expected=torch.zeros_like(v[...,:1]) if k=='delta' else v.mean(-1,keepdim=True)
                assert torch.equal(x[...,6:].cpu(),v) and torch.equal(x[...,:6].cpu(),expected.expand(-1,-1,-1,6))
            elif i==wid and k=='param_rms':
                assert torch.allclose(x,m.decoder.conv.weight.detach().square().mean().sqrt())
            else:assert torch.equal(x.cpu(),v) if torch.is_tensor(v) else x==v
    assert sched.state_dict()==old['sched'] and scaler.state_dict()==old['scaler']
    assert state['update']==36200 and scaler.get_scale()==65536 and actual['state'][wid]['step']==36186
    return dict(groups=len(actual['state']),predictor_step=actual['state'][wid]['step'],scaler=scaler.state_dict(),eden=sched.state_dict(),hours=state['hours_seen'])
class Index:
    def __len__(self):return len(self.items)
    def seconds(self,i):return self.items[i]['n']/16000
def main():
    P.mkdir(exist_ok=True)
    cfg=yaml.safe_load(CFG.read_text(encoding='utf-8-sig'))
    assert sha(CFG)=='34b3e48a1df3b390ae2e79c5fafcc0c9555874702df4e9e193dcef19e54368cf'
    for path,key in [(INIT,'weights'),(OLD,'continuation'),(TOKEN,'tokenizer'),(TRAIN,'manifest'),(ROOT/cfg['normalization']['implementation'],'normalization')]:
        assert sha(path)==cfg[key]['sha256'],key
    tok=Tokenizer.load(TOKEN);data=baseline();found=unicode_test(tok,data)
    print('Unicode PASS',len(found),flush=True)
    result=dict(config=cfg,config_sha256=sha(CFG),unicode_ids=found,baseline=metrics(*data))
    (P/'unicode.json').write_text(json.dumps(result,indent=2))
    parts=initialize('cuda')
    result['migration']=verify_migration(*parts,torch.load(OLD,map_location='cpu',weights_only=False))
    print('Policy A',result['migration'],flush=True)
    ds=Index();ds.items=[];pools={l:[] for l in ['hi','hi-en','en']};bad=set()
    with open(R/'v5_r1_ctc.csv',encoding='utf8') as f:
        for d,ledger in zip(rows(TRAIN),csv.DictReader(f),strict=True):
            assert d['id']==ledger['id']
            if ledger['norm_reason']!='feasible':bad.add(d['id'])
            ds.items.append({'n':d['n'],'id':d['id']})
            if 88000<=d['n']<=96000:pools[d['language']].append(d)
    plan=duration_batches(ds,72,True,36200)
    assert hashlib.sha256(json.dumps(plan).encode()).hexdigest()==cfg['qualification_checks']['full_epoch_dry_run']['plan_sha256']
    assert sorted(i for b in plan for i in b)==list(range(181520))
    assert len(set(d['id'] for d in ds.items))==181520 and len(bad)==135
    rng=random.Random(36200)
    for v in pools.values():rng.shuffle(v)
    sel=[pools[l][i] for i in range(4000) for l in pools]
    assert len(set(d['id'] for d in sel))==12000
    q=ROOT/'kaggle/build_v5/q2/qual.jsonl'
    assert sha(q)==cfg['sampling']['index_sha256'] and [d['id'] for d in sel[:96]]==[d['id'] for d in rows(q)]
    picks={d['id']:d for d in sel}
    for a in rows(R/'v5_audio.jsonl'):
        if a['id'] in picks:picks[a['id']]['digest']=a['digest']
    with (P/'pilot.jsonl').open('w',encoding='utf8',newline='\n') as f:
        for d in sel:
            assert target(d)==d['text_norm']
            rec={k:d[k] for k in ['id','n','language','digest','text_orig','text_norm']}
            rec['rnnt_only']=d['id'] in bad
            f.write(json.dumps(rec,ensure_ascii=False,separators=(',',':'))+'\n')
    result.update(hours=sum(d['n'] for d in ds.items)/57600000,pilot_hours=sum(d['n'] for d in sel)/57600000,
                  pilot_rnnt_only=sorted(set(picks)&bad),pilot_sha256=sha(P/'pilot.jsonl'),train_count=len(ds.items),eligible={k:len(v) for k,v in pools.items()})
    print('plan',len(result['pilot_rnnt_only']),result['pilot_hours'],flush=True)
    (P/'preflight.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
