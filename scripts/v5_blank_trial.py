"""Experiment B01. Decode three blank biases together on identical encoder outputs."""
from v5_matched_stress import (rows, clean, fast, add, root, model_for, LogMel,
    feature_lengths, duration_batches, torch, csv, json, Counter, edit_distance)
from scripts.audit_v5_languages import align

@torch.inference_mode()
def run(adapt=False, joiner=False):
    ids={r['id'] for r in rows}
    groups={r['group'] for r in rows}
    assert len(ids)==300
    with (root/'data/manifests/model2_v5_train_manual_filtered.jsonl').open(encoding='utf8') as f:
        for line in f:
            item=json.loads(line)
            assert item['id'] not in ids and item['group'] not in groups
    model,tok=model_for('avg')
    front=LogMel().cuda()
    biases=[0.25,0.5] if adapt else [0,-.5,.5]
    target=root/('reports/F01.csv' if adapt else 'reports/B01.csv')
    if joiner:
        assert not adapt
        biases=['clean','babble']
        target=root/'reports/J01.csv'
        heads=[torch.load(root/f'reports/J01_{arm}.pt',weights_only=True) for arm in biases]
    dev={r['id']:r for r in map(json.loads,(root/'experiments/v5/v5_dev_vaani.jsonl').open(encoding='utf8'))}
    assert all(dev[r['id']]['text']==r['reference'] and dev[r['id']]['group']==r['group'] for r in rows)
    with target.open('w',newline='') as file:
        writer=csv.writer(file)
        field='arm' if joiner else 'gain' if adapt else 'bias'
        writer.writerow(f'condition,index,lang,{field},seconds,words,chars,S,D,I,CE'.split(','))
        for cond,signals in [('original',clean),('cafe10',clean),('fast125',fast),('fast_cafe10',fast),('traffic10',clean)]:
            class Dataset:
                items=[dict(n=len(x)) for x in signals]
                def seconds(self,i):return len(signals[i])/16000
                def __len__(self):return len(signals)
            for batch in duration_batches(Dataset(),90,False):
                waves=[]
                for i in batch:
                    x=signals[i]
                    if cond.endswith('10'):
                        x=add(x,'STRAFFIC' if cond=='traffic10' else 'PCAFETER',i)
                    waves.append(torch.from_numpy(x))
                feats=front(torch.nn.utils.rnn.pad_sequence(waves,batch_first=True).cuda())
                lens=feature_lengths(torch.tensor([len(w) for w in waves])).cuda()
                if joiner:
                    enc,ll=model.encode(feats,lens)
                    hypotheses=[]
                    for params in heads:
                        model.joiner.encoder_proj.load_state_dict(params)
                        state=model.init_decoder_state(len(batch),'cuda')
                        hypotheses.extend(model._greedy_frames(enc,ll,state,5)['hyps'])
                elif adapt:
                    # Per-channel running log-energy excess over training mean, 50 frame prior.
                    steps=torch.arange(1,feats.size(1)+1,device=feats.device)[None,:,None]
                    excess=((feats-model.cmvn_mean).cumsum(1)/(steps+50)).clamp_min(0)
                    inputs=torch.cat([feats-g*excess for g in biases])
                    hypotheses=model.greedy_rnnt(inputs,lens.repeat(len(biases)))
                else:
                    enc,ll=model.encode(feats,lens)
                    bias=torch.tensor(biases,device='cuda').repeat_interleave(len(batch))
                    def adjust(module,args,output):
                        output[:,0]+=bias
                    hook=model.joiner.output_linear.register_forward_hook(adjust)
                    try:
                        state=model.init_decoder_state(len(bias),'cuda')
                        hypotheses=model._greedy_frames(enc.repeat(3,1,1),ll.repeat(3),state,5)['hyps']
                    finally:
                        hook.remove()
    
                for j,seq in enumerate(hypotheses):
                    i=batch[j%len(batch)]
                    r=rows[i]
                    ref=r['reference'].strip()
                    hyp=tok.decode(seq).strip()
                    counts=Counter(op for op,*_ in align(ref.split(),hyp.split()))
                    writer.writerow([cond,i,r['lang'],biases[j//len(batch)],len(signals[i])/16000,
                        len(ref.split()),len(ref),counts['S'],counts['D'],counts['I'],edit_distance(ref,hyp)])
            file.flush()
            print(cond,torch.cuda.max_memory_allocated(),flush=True)

if __name__=='__main__':
    import sys
    run('--adapt' in sys.argv,'--joiner' in sys.argv)

