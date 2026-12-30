from src.streaming.live_v5 import *
import csv
D=Path(__file__).parent
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def write(name,d):
    with (D/name).open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2)
integrity=read(D.parent/'model2_v5_streaming_parity/checkpoint_integrity.json')
for f,h in integrity['after'].items():assert sha(Path(f))==h
for f,h in {**integrity['prior_inputs'],**integrity['changed_in_prior_inputs']}.items():assert sha(Path(f))==h
torch.set_num_threads(2)
m,t=load()
ck=torch.load(CK,map_location='cpu',weights_only=True)
assert all(torch.equal(v,ck['model'][k]) for k,v in m.state_dict().items())
perf=dict(microphone=None,units='seconds, bytes, process CPU percent (100 per logical core)',
          unpaced_stress=read(D/'stress.json'),unpaced_replay={})
audio=dict(microphone=None,device_probe='Default MME opened inactive 44100 mono, then closed',fixtures=[])
parity=dict(microphone=[],prerecorded=[])
for backend in ['cpu','cuda']:
    result=read(next(D.glob(backend+'_*.json')))
    cases=result['cases']
    assert len(cases)==18
    for r in cases:
        key=dict(backend=backend,rate=r['rate'],lang=r['lang'],id=r['id'])
        s=r['metrics']
        v=r['parity']
        assert s['partials'] and v['token_equal'] and v['exact'] and not v['classification']
        assert r['archive_original_equal'] and v['raw_equal'] and v['pcm_equal']
        assert s['model_samples']==s['expected_16k'] and s['peak_pending_samples']<7440
        assert r['archived_offline_equal'] is not False
        audio['fixtures'].append(dict(key,**s,archive_equal=True,pcm_equal=True))
        parity['prerecorded'].append(dict(key,**v))
    perf['unpaced_replay'][backend]=dict(load_s=result['load_seconds'],gpu_peak_bytes=result['gpu_peak_bytes'],
        first_partial=stats([r['metrics']['first_partial_s'] for r in cases]),
        finish=stats([r['finish_s'] for r in cases]),rtf=stats([r['transport_rtf'] for r in cases]),
        cpu=stats([r['cpu_percent'] for r in cases]),max_sampled_rss=max(r['rss_bytes'] for r in cases))
print(perf['unpaced_replay'])
write('checkpoint_integrity.json',dict(sha256=sha(CK),path=str(CK),parameters=m.num_params(),hashes=integrity['after'],
 tokenizer_sha256=sha(TOK),embedded_tokenizer_verified=True,weights_equal=True,prior_implementation_hashes_verified=True,training=False))
write('performance_report.json',perf)
write('streaming_parity_results.json',parity)
write('audio_integrity_report.json',audio)
with (D/'microphone_test_results.csv').open('x',newline='',encoding='utf8') as f:
    w=csv.writer(f)
    w.writerow('test_id language duration_s device rate_hz first_partial_s finalization_s WER CER result'.split())
    w.writerow(['inactive_open','','','Realtek MME',44100,'','','','','PASS open and close only'])
    for lang in ['hi','hi-en','en']:
        w.writerow(['speech_'+lang,lang]+['']*7+['NOT TESTED'])
    for n in [30,120,300,600]:
        w.writerow(['planned_'+str(n)+'s']+['']*8+['NOT TESTED'])
