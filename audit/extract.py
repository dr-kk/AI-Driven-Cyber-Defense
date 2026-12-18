from pathlib import Path
import zipfile, pandas as pd, json, random, argparse
p=argparse.ArgumentParser(); p.add_argument('archive',type=Path); p.add_argument('--specialist',type=Path,required=True); p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent); args=p.parse_args()
ROOT=args.out; ROOT.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(args.archive)
z2=zipfile.ZipFile(args.specialist)
def load(s):
 src=z2 if 'foundation-sec' in s else z
 return pd.read_csv(src.open(next(n for n in src.namelist() if n.endswith(s))))
E=load('test_conflict_predictions.csv')
gt=load('benchmark_ground_truth.csv')
file=next(n for n in z.namelist() if n.endswith('benchmark_inputs.jsonl'))
X={x['sample_id']:x for x in map(json.loads,z.read(file).decode().splitlines())}
assert len(X)==1000
# Fixed seed; four matched flows per original benchmark group; same flows across conditions
rng=random.Random(42)
ids=[]
for group,df in gt.groupby('benchmark_group',sort=True):
 for ID in rng.sample(sorted(df.sample_id),4): ids.append((ID,group))
records=[]; conflicts=[]
for m in ['qwen2.5_3b','llama3.2_3b','qwen2.5_7b','foundation-sec_1.1-8b-fixed']:
 for stage,md in [('e3','DA'),('e4a','EO')]:
  d=load(f'{stage}_{m}_1000_results.csv')
  j=d.merge(E[['sample_id','y_true','y_pred','evidence_prediction','evidence_correct','decision_conflict','evidence_confidence']], on='sample_id',validate='one_to_one',suffixes=('','_assessor'))
  assert len(j)==1000 and (j.y_true==j.y_true_assessor).all() and (j.detector_prediction==j.y_pred).all()
  for (dc,ec),g in j.groupby(['detector_correct','evidence_correct']):
   conflicts.append(dict(model=m,mode=md,detector_correct=dc,evidence_correct=ec,n=len(g),corrected=int(g.error_corrected.sum()),propagated=int(g.error_propagated.sum()),new_error=int(g.new_error.sum()),agreement=int(g.agreement.sum())))
  for i,(ID,group) in enumerate(ids,1):
   row=d[d.sample_id==ID].iloc[0]
   raw=json.loads(row.raw_response)
   records.append(dict(audit_id=f'{i:02d}-{m}-{md}',flow_index=i,sample_id=ID,benchmark_group=group,model=m,mode=md,raw_evidence=json.dumps(X[ID],sort_keys=True),reason=raw['reason'],cited_features=json.dumps(raw['cited_features']),decision=raw['decision'],schema_valid=row.schema_valid,citation_valid=row.citation_valid))
pd.DataFrame(conflicts).to_csv(ROOT/'conflict_conditioned_analysis.csv',index=False)
pd.DataFrame(records).to_csv(ROOT/'narrative_sample.csv',index=False)
for i,(ID,group) in enumerate(ids,1):
 print(f'FLOW {i:02d} {ID} {group}')
 print(json.dumps(X[ID],separators=(',',':')))
 for r in records:
  if r['flow_index']==i:
   print(f"{r['model']} {r['mode']} : {r['reason']} | {r['cited_features']}")
 print()
