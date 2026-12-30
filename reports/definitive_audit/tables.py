from pathlib import Path
import json,csv,collections
p=Path(__file__).resolve().parent
def read(name):return list(csv.DictReader((p/name).open(encoding='utf-8-sig')))
def save(name,rows):
 with (p/name).open('w',encoding='utf-8-sig',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def pct(x,y):return round(100*x/y,5) if y else 'NA'
def hr(n):return round(n/57600000,8)
data=json.loads((p/'metrics.json').read_bytes())
sample=read('human_review_sample.csv')
reviews=read('listener_evidence.csv')
def table(key,d):
 q=collections.Counter(d);n=q['n'];assert sum(q[t] for t in 'ABCDE')==n
 def match(r):return key in ['all',r['language'],r['source'],r['language']+'/'+r['source']]
 chosen=[r for r in sample if match(r)]
 assert len(chosen)==q['sample_n']
 w=dict(source_or_language=key,total_recordings=n,total_hours=hr(q['samples']),sample_pending=len(chosen),sample_groups=len({r['group_id'] for r in chosen}),human_reviewed=q['listener_n'],listener_matches=q['listener_match'],listener_mismatches=q['D'],human_transcript_accuracy_observed_pct=pct(q['listener_match'],q['listener_n']),human_missing_word_rate_pct='NA',human_extra_word_rate_pct='NA',unintelligible_audio_rate_pct='NA',false_rejections=q['A_excluded'],false_rejection_rate_observed_pct=pct(q['A_excluded'],q['A']),false_acceptances=q['D_kept'],false_acceptance_rate_observed_pct=pct(q['D_kept'],q['D']),false_acceptances_without_hold=sum(r['category']=='D' and r['without_hold'] in ['strict','close_ctc'] for r in reviews if match(r)),estimated_usable_hours='NA',pending_hours_BCE=hr(sum(q[t+'_samples'] for t in 'BCE')))
 for t in 'ABCDE':w[t+'_count']=q[t];w[t+'_hours']=hr(q[t+'_samples'])
 for t in ['selected','whisper_exact','ctc_exact','strict','whisper_delete','whisper_insert','whisper_replace','script_flag','script_category','shared_category','uncertain','empty_whisper','length_guard','exact_uncertain','high_ctc_distance','original_changed','relabel','hyp_dev','hyp_mixed','ref_mixed','same_script_nonexact','boundary_only','digit_only','spelling_only','alias_only','cross_alias']:
  w[t+'_n']=q[t];w[t+'_pct']=pct(q[t],n)
 return w
save('language_quality_report.csv',[table(l,data[l]) for l in ['en','hi','hi-en','all']])
by=collections.defaultdict(collections.Counter)
for k,d in data.items():
 if '/' in k:by[k.split('/')[1]].update(d)
save('source_quality_report.csv',[table(k,by[k]) for k in sorted(by)])
save('source_language.csv',[table(k,data[k]) for k in sorted(data) if '/' in k])
for l in ['en','hi','hi-en','all']:
 t=table(l,data[l]);print(l,[(t[x+'_count'],t[x+'_hours']) for x in 'ABCDE'],t['pending_hours_BCE'],t['sample_groups'])
rows=read('hindi_evidence.csv')
for prefix in ['whisper','hindi']:
 for weighted in [False,True]:
  def total(k):return sum(int(r[k])*(float(r['weight']) if weighted else 1) for r in rows)
  print(prefix,weighted,pct(total(prefix+'_word_edits'),total('words')),pct(total(prefix+'_char_edits'),total('chars')),sum(r[prefix+'_exact']=='True' for r in rows))

