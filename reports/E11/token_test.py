from pathlib import Path
import sys,hashlib,json,csv,collections
D=Path(__file__).resolve().parent
R=D.parents[1]
sys.path[:0]=[str(R),str(R/'scripts'),str(Path(sys.prefix)/'live_deps')]
def read(p):
    with p.open(encoding='utf8') as f:
        for line in f:yield json.loads(line)
def toks():
    from src.text.tokenizer import Tokenizer,SPTokenizer
    return [Tokenizer.load(R/'tokenizers/cp_test4_v1.json')]+[SPTokenizer(D/f'sp{k}.model') for k in (512,1024)]
if __name__=='__main__':
    import sentencepiece as sp
    p=R/'data/manifests/model2_v5_train_manual_filtered.jsonl'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520'
    train=[]
    for r in read(p):
        assert r['text']==r['text_orig']
        train.append((r['language'],r['text'],r['n']))
    print(len(train),sp.__version__,flush=True)
    for k in [512,1024]:
        prefix=str(D/f'sp{k}')
        assert not Path(prefix+'.model').exists()
        sp.SentencePieceTrainer.train(sentence_iterator=(s for _,s,_ in train),model_prefix=prefix,vocab_size=k,model_type='unigram',normalization_rule_name='identity',character_coverage=1.0,remove_extra_whitespaces=False,pad_id=0,pad_piece='<blank>',unk_id=1,bos_id=-1,eos_id=-1,num_threads=1,shuffle_input_sentence=False,minloglevel=2)
        print('trained',k,flush=True)
    out=collections.defaultdict(collections.Counter)
    for t in toks():
        for split,data in [('reserved',[(r['language'],r['text'],r['n']) for r in read(R/'reports/E05/reserved.jsonl')]),('train',train)]:
            for l,s,n in data:
                ids=t.encode(s);f=1+(n-400)//160
                frames=((f-7)//2+1)//2
                a=out[split,l,len(t)]
                a.update(dict(clips=1,tokens=len(ids),frames=frames,samples=n,unknown=ids.count(1),mismatch=int(t.decode(ids)!=s),infeasible=int(len(ids)+sum(i==j for i,j in zip(ids,ids[1:]))>frames)))
    with (D/'density.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['split','language','vocab',*next(iter(out.values())).keys(),'tokens_per_second','tokens_per_frame'])
        for k,v in out.items():w.writerow([*k,*v.values(),v['tokens']*16000/v['samples'],v['tokens']/v['frames']])
