import sys,os,csv
from pathlib import Path
os.environ['GRADIO_ANALYTICS_ENABLED']='False'
sys.path.insert(0,str(Path(__file__).parent/'space'))
from app import transcribe
rows=list(csv.DictReader(open('reports/model2_v5_microphone_checkpoint_comparison/per_recording_results.csv',encoding='utf-8-sig')))
n=0
for r in rows:
    if r['checkpoint']=='avg':
        assert transcribe(r['path'])[0]==r['prediction'].strip(),r['clip']
        n+=1
print(n,'local predictions matched')
