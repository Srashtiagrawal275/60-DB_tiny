from setup_eval import *
res=[]
with torch.inference_mode():
 for r in rows:
  if int(r['exact']):continue
  ids=run(pcm(r))
  res.append(dict(id=r['id'],offline_match=ids==json.loads(r['offline_tokens']),stream=tok.decode(ids)))
print(sum(x['offline_match'] for x in res),'of',len(res))
save('feature_only.json',res)
