"""Factor attention visibility and convolution chunk handling on frozen V5."""
from e06_diag import *
@torch.inference_mode()
def main():
 torch.set_num_threads(1);m,t=load('cuda');cpu,_=load();front=LogMel().cuda()
 orig=m.encoder._get_attn_mask
 old={r['pair']:r for i in range(4) for r in read(d/f'scores{i}.jsonl') if r['part']=='test'}
 with (d/'factor.jsonl').open('w') as out:
    for r in json.loads((d/'panel.json').read_text()):
        if r['part']!='test':continue
        x=torch.from_numpy(samples(r).astype('float32')/32768).cuda()
        f=front(x[None]);ll=torch.tensor([f.size(1)],device='cuda')
        enc=[]
        for chunks,mask in [(16,'stream'),(16,'past'),(16,'future'),(16,'all'),(-1,'stream'),(-1,'all')]:
            m.encoder.chunk_size=(chunks,)
            def visibility(x,*args):
                if mask=='stream':return orig(x,16,8)
                if mask=='past':return orig(x,16,-1)
                if mask=='future':
                    c=torch.arange(len(x),device=x.device)//16
                    return c[None,:]<c[:,None]-8
                return None
            m.encoder._get_attn_mask=visibility
            z,l=m.encode(f,ll);enc.append(z)
        hyps=cpu._greedy_frames(torch.cat(enc).cpu(),l.cpu().expand(6),cpu.init_decoder_state(6,'cpu'),5)['hyps']
        preds=[t.decode(h).strip() for h in hyps]
        base=old[r['pair']]['pred']
        err=[edit_distance(r['text'].split(),a.split()) for a in preds]
        print(json.dumps(dict(pair=r['pair'],lang=r['language'],words=len(r['text'].split()),errors=err,parity=[preds[0]==base['greedy'],preds[-1]==base['full']])),file=out,flush=True)
if __name__=='__main__':main()
