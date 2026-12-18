"""Deterministic post-hoc screening of standalone LLM narrative claims.
No inference, no human ratings. Rules intentionally conservative and not exhaustive.
Run with archive path as first arg, writes audited CSVs to --out (default script folder).
"""
from pathlib import Path
import argparse, zipfile, json, re, pandas as pd
p=argparse.ArgumentParser();p.add_argument('archive',type=Path); p.add_argument('--specialist',type=Path,required=True);p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent); args=p.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(args.archive)
z2=zipfile.ZipFile(args.specialist)
def load(s):
 src=z2 if 'foundation-sec' in s else z
 return pd.read_csv(src.open(next(n for n in src.namelist() if n.endswith(s))))
X={r['sample_id']:r for r in map(json.loads,z.read(next(n for n in z.namelist() if n.endswith('benchmark_inputs.jsonl'))).decode().splitlines())}
def match(pattern, reason): return bool(re.search(pattern,reason,re.I))
rows=[]
for m in ['qwen2.5_3b','llama3.2_3b','qwen2.5_7b','foundation-sec_1.1-8b-fixed']:
 for stage,mode in [('e3','DA'),('e4a','EO')]:
  d=load(f'{stage}_{m}_1000_results.csv')
  for _,row in d.iterrows():
   x=X[row.sample_id]; j=json.loads(row.raw_response); reason=j['reason']; flags=[]; metadata=[]; ambiguous=[]
   # Metadata direction is only a potential discrepancy: a reason may describe its own assessment, not the detector.
   # For raw observations use explicit zero/nonzero or categorical checks; no numerical cutoff for 'high' continuous features.
   if mode=='DA' and ((x['p_attack']>=.5 and match(r'\blow attack probability\b',reason)) or (x['p_attack']<.5 and match(r'\bhigh attack probability\b',reason))):
    metadata.append('metadata_probability_direction')
   if mode=='DA' and x['y_pred']==0 and match(r'\bhigh confidence attack prediction\b',reason):
    metadata.append('metadata_detector_label')
   if (x['sloss']+x['dloss']==0 and match(r'(?<!no )(?<!not )(?<!without )(?<!absence of )(?<!lack of )\b(?:high|significant|excessive|substantial) packet loss\b',reason)):
    flags.append('positive_loss_with_zero_loss')
   if (x['sloss']+x['dloss']>0 and match(r'\b(?:no|zero) packet loss\b',reason)):
    flags.append('zero_loss_with_positive_loss')
   if (x['dbytes']>0 and match(r'\bzero (?:bytes received|destination bytes|received bytes)\b|\bno bytes received\b',reason)):
    flags.append('zero_destination_bytes_with_positive_bytes')
   if (x['sbytes']+x['dbytes']>0 and match(r'\bzero data transfer\b|\bno data transfer\b',reason)):
    ambiguous.append('zero_transfer_with_positive_bytes')
   # Explicit protocol/state pair declarations only, excluding attack names.
   for proto in ['tcp','udp']:
    if proto!=x['proto'].lower() and match(r'\b'+proto+r'\s+(?:FIN\s+|CON\s+|INT\s+)?(?:packet|flow|traffic|connection|query)\b',reason):
     flags.append('protocol_mismatch')
   if x['state'].upper()!='FIN' and match(r'\bFIN (?:state|packet|flag|flags)\b',reason):
    # FIN flag not strictly excluded by non-FIN flow state: only encode explicit state mismatch
    if match(r'\bFIN state\b',reason):
     flags.append('state_mismatch')
   if x['state'].upper()!='CON' and match(r'\bCON state\b',reason): flags.append('state_mismatch')
   # Field semantic/availability issues: rate and SYN-specific loss are not raw features;
   # neither a sequence of states nor packet-level flags is observed.
   gap=[]
   if match(r'\b(?:SYN[- ]?ACK|SYNACK) rate\b',reason):
    gap.append('synack_rate_not_measured')
   if match(r'\bSYN(?:[- ]ACK)? loss\b',reason):
    gap.append('syn_specific_loss_not_measured')
   if match(r'\bstate transitions?\b|\bstate changes?\b',reason):
    gap.append('state_sequence_not_measured')
   # Non-diagnostic markers: named subtype, not a factual contradiction by itself.
   named=match(r'\b(?:DDoS|DoS|SYN flood|DNS amplification|port scan(?:ning)?|scanning activity|scanning|brute[- ]force|SQL injection|malware|botnet|exfiltration|reconnaissance|exploit(?:ation)?)\b',reason)
   # In EO, detector metadata is not supplied; flag explicit references, not generic confidence.
   if mode=='EO' and match(r'\b(?:detector|attack probability)\b',reason):gap.append('withheld_detector_reference')
   rows.append(dict(model=m,mode=mode,sample_id=row.sample_id,benchmark_group=row.benchmark_group,decision=j['decision'],schema_valid=row.schema_valid,citation_valid=row.citation_valid,reason=reason,direct_mismatch=bool(flags),metadata_discrepancy=bool(metadata),ambiguous_transfer=bool(ambiguous),grounding_gap=bool(gap),attack_subtype_mention=named,flags=';'.join(sorted(set(flags))),metadata_flags=';'.join(sorted(set(metadata))),ambiguous_flags=';'.join(sorted(set(ambiguous))),gap_flags=';'.join(sorted(set(gap))),p_attack=x['p_attack'],detector_prediction=x['y_pred'],proto=x['proto'],state=x['state'],sloss=x['sloss'],dloss=x['dloss'],sbytes=x['sbytes'],dbytes=x['dbytes'],synack=x['synack']))
d=pd.DataFrame(rows)
assert len(d)==8000 and not d.duplicated(['model','mode','sample_id']).any()
d['screen_flag']=d.direct_mismatch|d.metadata_discrepancy|d.ambiguous_transfer|d.grounding_gap
d.to_csv(args.out/'narrative_audit_cases.csv',index=False)
s=d.groupby(['model','mode']).agg(n=('sample_id','size'),direct_mismatches=('direct_mismatch','sum'),metadata_discrepancies=('metadata_discrepancy','sum'),ambiguous_transfers=('ambiguous_transfer','sum'),grounding_gaps=('grounding_gap','sum'),any_screen_flag=('screen_flag','sum'),attack_subtype_mentions=('attack_subtype_mention','sum')).reset_index()
s.to_csv(args.out/'narrative_audit_summary.csv',index=False)
print(s.to_string(index=False))
for col in ['flags','metadata_flags','ambiguous_flags','gap_flags']:
 print('\n',col)
 for flag,count in d[col].str.split(';').explode().value_counts().items():
  if flag: print(flag,count)
print('\nStructural compliance among screened flagged narratives',d[d.screen_flag].schema_valid.mean(),d[d.screen_flag].citation_valid.mean())
print('\nExemplars by rule')
for col in ['flags','metadata_flags','ambiguous_flags','gap_flags']:
 for flag in sorted(set(';'.join(d[col]).split(';'))-{''}):
  print('\n'+flag)
  k=d[d[col].str.split(';').apply(lambda ls:flag in ls)]
  print(k[['model','mode','sample_id','reason','p_attack','detector_prediction','proto','state','sloss','dloss','sbytes','dbytes','synack']].head(3).to_string(index=False))
