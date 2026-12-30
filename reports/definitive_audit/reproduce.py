"""Run last. Verify outputs and produce checksum index. This script does not change data."""
from pathlib import Path
import csv,json,sys,hashlib,platform,rapidfuzz,unicodedata,collections,wave,subprocess
p=Path(__file__).parent.resolve()
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def csvrows(name):
 with (p/name).open(encoding='utf-8-sig') as f:yield from csv.DictReader(f)
seen=set();counts=collections.Counter();allowed=set()
for r in csvrows('recording_classification.csv'):
 i=r['recording_id'];assert i not in seen;seen.add(i);counts[r['class']]+=1
 if r['class']=='A':allowed.add(i)
assert len(seen)==176975 and allowed=={r['recording_id'] for r in csvrows('verified_A_only.csv')}
new=set();langs=collections.Counter();cells=collections.Counter();hours=0
for r in csvrows('human_review_sample.csv'):
 i=r['recording_id'];assert i in seen and i not in new and r['reviewer_decision']=='pending'
 new.add(i);langs[r['language']]+=1;cells[r['stratum']]+=1
 with wave.open(str(p/r['audio_path'])) as w:
  assert w.getframerate()==16000 and w.getnframes()==round(float(r['duration'])*16000)
  assert hashlib.sha256(w.readframes(w.getnframes())).hexdigest()==r['pcm_sha256']
 hours+=float(r['duration'])/3600
assert langs==dict(en=300,hi=300,**{'hi-en':300})
assert not new.intersection(r['recording_id'] for r in csvrows('listener_evidence.csv'))
assert all(cells[r['stratum']]==int(r['stratum_n']) for r in csvrows('human_review_sample.csv'))
assert sum(int(r['total_recordings']) for r in csvrows('source_quality_report.csv'))==len(seen)
assert sum(1 for _ in csvrows('hindi_evidence.csv'))==300
def run(cmd):return subprocess.check_output(cmd,text=True).strip()
gpu=run([r'.venv310gpu\Scripts\python.exe','-c',"import sys;sys.path.insert(0,'hf_access_test/definitive/deps');import numpy,torch,transformers,safetensors,tokenizers;print(sys.version,torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),numpy.__version__,transformers.__version__,safetensors.__version__,tokenizers.__version__)"])
print(counts,len(cells),hours,gpu)
paths=list(map(Path,['data/manifests/model2_v5_train_manual_filtered.jsonl','experiments/v5/label_scan/scan.jsonl','experiments/v5/listening_validation/review_sheet.csv','reports/phase1/whisper_all.json','reports/phase1/pcm_integrity.json','hf_access_test/Review12.html','hf_access_test/review12_holds.json','hf_access_test/nptel_check/review_queue.json','hf_access_test/finetune_v1/full.jsonl','hf_access_test/whisper_all/inputs/plan.bin','hf_access_test/whisper_all/kernel/pilot.ipynb','kaggle/whisper_verify.py','kaggle/build_whisper_verify.py','scripts/whisper_plan.py','scripts/v5_prepare_private.py','scripts/v5_label_scan.py','scripts/m2_cleanup_proposal.py','scripts/whisper_compare.py','scripts/v5_review12.py','scripts/v5_review90.py']))
for glob in ['hf_access_test/whisper_all/v2/*.log','hf_access_test/whisper_all/v2/part*.jsonl','hf_access_test/whisper_all/v2_audit/*.jsonl','hf_access_test/definitive/*.json','hf_access_test/definitive/model.safetensors','hf_access_test/whisper_small/*']:
 paths.extend(f for f in Path('.').glob(glob) if f.is_file())
inputs={f.as_posix():sha(f) for f in sorted(paths)}
inputs['~/Downloads/speech-ratings-short-12.json']=sha(Path.home()/'Downloads/speech-ratings-short-12.json')
outputs={f.name:sha(f) for f in sorted(p.iterdir()) if f.is_file() and f.name!='checksums.json'}
(p/'checksums.json').write_text(json.dumps(dict(method='1.0',python=sys.version,unicode=unicodedata.unidata_version,rapidfuzz=rapidfuzz.__version__,gpu_env=gpu,platform=platform.platform(),class_counts=counts,strata=len(cells),sample_hours=hours,inputs=inputs,files=outputs),indent=2),encoding='utf8')

