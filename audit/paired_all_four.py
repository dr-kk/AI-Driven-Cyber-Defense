"""Offline matched-ID audit, two archives, no model inference."""
from pathlib import Path
import argparse,zipfile,hashlib,json
import numpy as np,pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score
p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--specialist',type=Path,required=True);p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(a.archive);s=zipfile.ZipFile(a.specialist)
def get(q,n): return q.read(next(t for t in q.namelist() if t.endswith(n)))
def df(q,n): return pd.read_csv(__import__('io').BytesIO(get(q,n)))
truth=df(z,'benchmark_ground_truth.csv').set_index('sample_id').sort_index()
inp=hashlib.sha256(get(z,'benchmark_inputs.jsonl')).hexdigest()
spec='foundation-sec_1.1-8b-fixed'
models=['qwen2.5_3b','llama3.2_3b','qwen2.5_7b',spec]
ps=[]; metrics=[]; group_rows=[]
for m in models:
 q=s if m==spec else z
 d={}
 for phase,mode in [('e3','DA'),('e4a','EO')]:
  r=df(q,f'{phase}_{m}_1000_results.csv').set_index('sample_id').sort_index()
  assert len(r)==1000 and r.index.is_unique and r.index.equals(truth.index)
  assert (r.y_true==truth.y_true).all() and (r.benchmark_group==truth.benchmark_group).all()
  assert r.valid_decision.all() and r.schema_valid.all()
  if m==spec:
   cfg=json.loads(get(q,f'{phase}_{m}_config.json'));baseline=json.loads(get(z,f'{phase}_qwen2.5_3b_config.json'))
   assert cfg['input_sha256']==inp==baseline['input_sha256']
   assert cfg['system']==baseline['system'] and cfg['options']==baseline['options'] and cfg['format']==baseline['format']
   raw=[json.loads(x) for x in get(q,f'{phase}_{m}_responses.jsonl').splitlines() if x.strip()]
   assert len(raw)==1000 and len({x['sample_id'] for x in raw})==1000
   rr=pd.DataFrame(raw).set_index('sample_id').sort_index()
   assert rr.index.equals(r.index) and (rr.raw_response==r.raw_response).all()
   assert (rr.llm_prediction==r.llm_prediction).all()
  assert ((r.llm_prediction==r.y_true)==r.llm_correct).all()
  assert ((r.detector_prediction==r.y_true)==r.detector_correct).all()
  y=r.y_true;pred=r.llm_prediction
  metrics.append(dict(model=m,mode=mode,n=len(r),accuracy=r.llm_correct.mean(),macro_f1=f1_score(y,pred,average='macro'),attack_rate=(pred==1).mean(),fpr=(pred[y==0]==1).mean(),fnr=(pred[y==1]==0).mean(),agreement=r.agreement.mean(),ECR=r.loc[~r.detector_correct,'error_corrected'].mean(),EPR=r.loc[~r.detector_correct,'error_propagated'].mean(),NER=r.loc[r.detector_correct,'new_error'].mean(),citation=r.citation_valid.mean(),median=r.latency_seconds.median(),p95=r.latency_seconds.quantile(.95)))
  d[phase]=r
 x,y=d['e3'],d['e4a']; c=x.llm_correct; v=y.llm_correct
 assert (x.detector_prediction==y.detector_prediction).all()
 improved=int((~c&v).sum()); degraded=int((c&~v).sum()); changed=int((x.llm_prediction!=y.llm_prediction).sum())
 ps.append(dict(model=m,delta_pp=100*(v.mean()-c.mean()),improved=improved,degraded=degraded,changed=changed,raw_p=binomtest(improved,improved+degraded,.5).pvalue if improved+degraded else 1.))
 for g in sorted(x.benchmark_group.unique()):
  mask=x.benchmark_group==g
  group_rows.append(dict(model=m,group=g,n=int(mask.sum()),improved=int((mask&~c&v).sum()),degraded=int((mask&c&~v).sum()),changed=int((mask&(x.llm_prediction!=y.llm_prediction)).sum())))
pvals=pd.DataFrame(ps);order=pvals.raw_p.argsort().to_numpy();adj=np.zeros(len(order));running=0.
for rank,i in enumerate(order):running=max(running,min(1.,(len(order)-rank)*pvals.raw_p.iloc[i]));adj[i]=running
pvals['holm_p']=adj
pvals.to_csv(a.out/'paired_all_four.csv',index=False)
pd.DataFrame(metrics).to_csv(a.out/'all_four_metrics.csv',index=False)
pd.DataFrame(group_rows).to_csv(a.out/'paired_groupwise_all_four.csv',index=False)
print(pvals.to_string(index=False));print(pd.DataFrame(metrics).tail(2).to_string(index=False))
