"""Replay the है / हैं contrast. Compares whole-sequence scores, never edits labels."""
import sys,csv,json,hashlib,time
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(Path(sys.prefix)/'live_deps')]
import torchaudio
import torch
import numpy as np
from src.streaming.live_v5 import load,CK,TOK,sha
from src.audio.features import LogMel
from scripts.audit_v5_languages import align
from src.text.v5_p250 import encode
from scripts.v5_r1_data import target

p=root/'reports/model2_v5_averaged_qualification'
out=root/'reports/v5_hain_replay'
out.mkdir(exist_ok=True)
plain,nasal='है','हैं'

validation=[]
def score(m,tok,enc,strings):
    ids=[torch.tensor(encode(tok,s),dtype=torch.long) for s in strings]
    assert all(1 not in seq for seq in ids)
    lengths=torch.tensor([len(seq) for seq in ids],dtype=torch.int32)
    padded=torch.nn.utils.rnn.pad_sequence(ids,batch_first=True)
    padded=padded.to(enc.device)
    dec=m.decoder(torch.nn.functional.pad(padded,(1,0),value=0))
    logits=m.joint_logits(enc,dec)
    lens=torch.full((len(strings),),enc.size(1),dtype=torch.int32)
    # RNN-T forward recurrence. For every time frame add label transitions
    # along the token axis, then advance one frame via blank.
    lp=logits.log_softmax(-1)
    blank=lp[:,:,:,0].cpu().numpy()
    token=lp[:,:,:-1].gather(3,padded[:,None,:,None].expand(-1,enc.size(1),-1,1)).squeeze(-1).cpu().numpy()
    alpha=np.full((len(strings),padded.size(1)+1),-np.inf)
    alpha[:,0]=0
    prefix=np.zeros_like(alpha)
    for t in range(enc.size(1)):
        np.cumsum(token[:,t],axis=1,dtype=np.float64,out=prefix[:,1:])
        alpha=prefix+np.logaddexp.accumulate(alpha-prefix,axis=1)+blank[:,t]
    costs=torch.from_numpy(-alpha[np.arange(len(strings)),lengths.numpy()])
    assert torch.isfinite(costs).all()
    if len(validation)<50:
        check=torchaudio.functional.rnnt_loss(logits.contiguous(),padded.int(),lens.cuda(),lengths.cuda(),blank=0,reduction='none')
        err=float((costs-check.cpu()).abs().max())
        assert err<0.001,err
        validation.append(err)
    return costs.tolist()

def data_check(tok):
    files=[root/'data/manifests/model2_v5_train_manual_filtered.jsonl',root/'reports/model2_v5_pilot250/pilot.jsonl']
    assert sha(files[0])=='0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520'
    pilot={d['id']:d['text_norm'] for d in map(json.loads,files[1].open(encoding='utf8'))}
    checks=Counter()
    with files[0].open(encoding='utf8') as f:
        for line in f:
            d=json.loads(line)
            checks['manifest_rows']+=1
            if nasal not in d['text_orig'].split() and nasal not in d['text_norm'].split() and d['id'] not in pilot:continue
            t=target(d)
            n=t.split().count(nasal)
            before=d['text_orig'].split()
            assert len(before)==len(t.split())
            for a,b in zip(before,t.split()):
                if a==nasal:
                    checks['original_hain']+=1
                    assert b==nasal
                elif b==nasal:
                    assert a==plain+'\u0901'
                    checks['converted_chandrabindu']+=1
            checks['train_hain']+=n
            if d['id'] in pilot:
                assert pilot[d['id']]==t
                assert tok.decode(encode(tok,t)).split().count(nasal)==n
                checks['pilot_hain']+=n
                checks['pilot_rows']+=1
    assert checks['pilot_rows']==len(pilot)==12000
    return dict(checks,tokens={v:tok.encode(v) for v in (plain,nasal)},checkpoint=sha(CK),tokenizer=sha(TOK))

def batches(rows,audio,m,front,*,historical=False):
    from src.data.packed import feature_lengths
    from src.data.packed import duration_batches
    import soundfile as sf
    class Dataset:
        items=[{'n':round(float(r['seconds'])*16000)} for r in rows]
        def seconds(self,i):return self.items[i]['n']/16000
        def __len__(self):return len(self.items)
    def read(i):
        name=rows[i]['id']
        if name in audio:x=audio[name]
        else:
            path=Path('D:/STT-60db-data/raw/en_cv28_india_v5/flac16k')/(name.split(':')[1][:-4]+'.flac')
            x,sr=sf.read(path,dtype='int16')
            assert sr==16000
        assert len(x)==Dataset.items[i]['n']
        return torch.tensor(x.astype(np.float32)/32768)
    for group in duration_batches(Dataset(),90,False):
        wavs=[read(i) for i in group]
        sizes=feature_lengths(torch.tensor(list(map(len,wavs)))).cuda()
        feats=front(torch.nn.utils.rnn.pad_sequence(wavs,batch_first=True).cuda())
        # Preserve the original audit's exact padding path when reproducing it.
        enc,ll=(m._encode_dense if historical else m.encode)(feats,sizes)
        hyps=m._greedy_frames(enc,ll,m.init_decoder_state(len(group),'cuda'),5)['hyps']
        for j,i in enumerate(group):
            yield i,rows[i],enc[j:j+1,:int(ll[j])],hyps[j]

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    m,tok=load('cuda')
    front=LogMel().cuda()
    audit=data_check(tok)
    print(audit,flush=True)
    rows=list(csv.DictReader((p/'paired_scores.csv').open(encoding='utf-8-sig')))
    audio=np.load(p/'dev_audio.npz')
    stats=Counter()
    with (out/'pairs.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['index','lang','word_index','target','position','prediction','replay_equal','ctc_hain_count','ref_nasal_advantage','greedy_nasal_advantage','ctc_form'])
        for i,r,enc,ids in batches(rows,audio,m,front,historical=True):
            ref=r['reference'].split()
            if not {nasal,plain}.intersection(ref):continue
            hyp=tok.decode(ids).strip()
            same=hyp==r['average'].strip()
            stats['clips']+=1
            stats['equal']+=int(same)
            stats['greedy_hain']+=hyp.split().count(nasal)
            ctc=tok.decode([j for j in m.ctc_out(enc)[0].argmax(-1).unique_consecutive().tolist() if j!=0])
            nc=ctc.split().count(nasal)
            ctc_at={k:b for op,a,b,k in align(ref,ctc.split()) if op!='I'}
            stats['ctc_hain']+=nc
            hw=hyp.split()
            j=0
            todo=[]
            strings=[]
            for op,a,b,k in align(ref,hw):
                if a in (plain,nasal):
                    def pair(words,pos):
                        return [' '.join(words[:pos]+[v]+words[pos+1:]) for v in (plain,nasal)]
                    strings+=pair(ref,k)
                    direct=b in (plain,nasal)
                    if direct:strings+=pair(hw,j)
                    todo.append(([i,r['lang'],k,'hain' if a==nasal else 'hai','last' if k==len(ref)-1 else 'internal',
                                'hain' if b==nasal else 'hai' if b==plain else 'deleted' if not b else 'other',int(same),nc],direct))
                j+=int(op!='D')
            costs=[]
            for start in range(0,len(strings),4):
                costs+=score(m,tok,enc,strings[start:start+4])
            it=iter(costs)
            for row,direct in todo:
                w.writerow(row+[next(it)-next(it),next(it)-next(it) if direct else '',{nasal:'hain',plain:'hai'}.get(ctc_at[row[2]],'other')])
            assert next(it,None) is None
            if stats['clips']%25==0 or stats['clips']<4:
                f.flush()
                print(stats,time.time(),flush=True)
    audit.update(stats)
    audit.update(checked_batches=len(validation),max_score_difference=max(validation))
    (out/'integrity.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    print(stats)

if __name__=='__main__':main()
