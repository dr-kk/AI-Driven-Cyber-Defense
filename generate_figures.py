"""Generate publication figures from the frozen revision summary CSV/JSON files."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import PercentFormatter
P=Path(__file__).resolve().parent
D=P/'data'; O=P/'figures'; O.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':8.5,'axes.titlesize':9,'legend.fontsize':7.6,'figure.dpi':180,'pdf.fonttype':42})
blue='#345e83'; orange='#bc642f'; teal='#287c73'; grey='#777777'; purple='#765c91'
def save(fig,name):
 fig.savefig(O/(name+'.pdf'),bbox_inches='tight',pad_inches=.04)
 plt.close(fig)
def frame(ax,x,y,w,h,title,sub,fc):
 p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=.055',fc=fc,ec='#40566a',lw=.9);ax.add_patch(p)
 ax.text(x+w/2,y+h*.62,title,ha='center',va='center',weight='bold',fontsize=8.5)
 ax.text(x+w/2,y+h*.28,sub,ha='center',va='center',fontsize=7.4)
def arrow(ax,x,y,x2,y2):
 ax.add_patch(FancyArrowPatch((x,y),(x2,y2),arrowstyle='-|>',mutation_scale=10,color='#40566a',lw=1,shrinkA=1,shrinkB=1))
f,ax=plt.subplots(figsize=(7.2,2.5));ax.set(xlim=(0,10),ylim=(0,3.4));ax.axis('off')
frame(ax,.12,1.29,1.42,.76,'Raw flow','feature record','#edf2f5')
frame(ax,2.01,2.32,1.75,.76,'Primary IDS','score $p$, label $d$','#e1edf5')
frame(ax,2.01,.45,1.75,.76,'Assessor','score $q$, label $e$','#e1edf5')
frame(ax,4.25,1.29,1.76,.76,'Conflict gate','conf. / agree. / gap','#e6f0e9')
frame(ax,6.51,1.29,1.78,.76,'Optional LLM','schema + evidence','#f7ebdf')
frame(ax,8.72,2.32,1.14,.76,'Admit','label $d$','#e2f0e8')
frame(ax,8.72,.45,1.14,.76,'Refer','analyst','#f4e5e2')
arrow(ax,1.54,1.78,2.01,2.69);arrow(ax,1.54,1.50,2.01,.83)
arrow(ax,3.76,2.69,4.25,1.82);arrow(ax,3.76,.83,4.25,1.51)
arrow(ax,6.01,1.67,6.51,1.67);ax.text(6.26,1.81,'pass',ha='center',fontsize=7)
arrow(ax,8.29,1.8,8.72,2.58);arrow(ax,8.29,1.48,8.72,1.02)
ax.plot([5.12,5.12,8.43],[1.29,.21,.21],color='#40566a',lw=1);arrow(ax,8.43,.21,8.72,.63);ax.text(6.50,.28,'gate rejection',ha='center',fontsize=7)
ax.plot([5.12,5.12,8.43],[2.05,3.27,3.27],color='#40566a',lw=1);arrow(ax,8.43,3.27,8.72,2.92);ax.text(6.65,3.33,'gate-only admission',ha='center',fontsize=7)
save(f,'architecture')
# Calibration: use threshold sensitivity rather than arbitrary rank sampling
d=pd.read_csv(D/'E2'/'risk_coverage.csv')
f,ax=plt.subplots(figsize=(3.5,2.5))
for (name,g),c in zip(d.groupby('method',sort=False),[blue,orange,teal]):
 ax.plot(100*g.coverage,100*g.risk,label=name,color=c,lw=1.35)
ax.set(xlabel='Coverage (%)',ylabel='Selective risk (%)',xlim=(55,100),ylim=(0,15))
ax.legend(loc='upper left');ax.grid(alpha=.2);save(f,'risk_coverage')
# Reasoning bias/error: read eight configurations directly.
rows=[]
for pretty,tag in [('Qwen 3B','qwen2.5_3b'),('Llama 3B','llama3.2_3b'),('Qwen 7B','qwen2.5_7b'),('Found. 8B','foundation-sec_1.1-8b-fixed')]:
 for mode,prefix in [('DA','e3'),('EO','e4a')]:
  s=json.loads((D/'E3'/f'{prefix}_{tag}_1000_summary.json').read_text())
  rows.append((pretty+'\n'+mode,s))
f,ax=plt.subplots(figsize=(7.3,2.50));x=np.arange(8);w=.26
for j,(field,label,c) in enumerate([('error_correction_rate','Errors corrected',teal),('error_propagation_rate','Errors propagated',orange),('new_error_rate','New errors',blue)]):
 ax.bar(x+(j-1)*w,[100*s[field] for _,s in rows],w,label=label,color=c)
ax.set(xticks=x,xticklabels=[r[0] for r in rows],ylabel='Rate (%)',ylim=(0,112));ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.115));ax.grid(axis='y',alpha=.2);save(f,'llm_errors')
# Matched risk, log-scale reveals low-coverage differences.
d=pd.read_csv(D/'A2'/'A2_matched_coverage.csv')
f,ax=plt.subplots(figsize=(3.5,2.55))
for key,label,c,mark in [('B1_PrimaryConfidence','Primary',blue,'o'),('B2_SecondaryConfidence','Secondary',grey,'s'),('B3_MeanEnsembleConfidence','Mean ensemble',orange,'^'),('B4_MinConfidence','Min confidence',purple,'D'),('B8_Proposed','Conflict gate',teal,'P')]:
 g=d[d.Method==key].sort_values('Target');ax.plot(g.Coverage_pct,g.Risk_pct,marker=mark,label=label,color=c,lw=1.25,ms=4.5)
ax.set(xlabel='Matched coverage (%)',ylabel='Selective risk (%)',yscale='log');ax.legend(ncol=2,loc='upper left',fontsize=7.2);ax.grid(alpha=.2,which='both');save(f,'matched_risk')
# Capture-specific failure and integrated LLM comparisons
d=pd.read_csv(D/'A3'/'Consolidated'/'A16_CIC_capturewise.csv')
g=d[(d.Method=='proposed') & (d.Target==.7)]
f,ax=plt.subplots(figsize=(3.5,2.4));x=np.arange(3)
ax.bar(x-.18,g.Coverage_pct,.34,label='Coverage',color=blue);ax.bar(x+.18,g.Risk_pct,.34,label='Selective risk',color=orange)
ax.set(xticks=x,xticklabels=['DDoS capture','PortScan capture','Morning'],ylabel='Percent',ylim=(0,110));ax.tick_params(axis='x',labelsize=7.1);ax.legend(loc='upper left');ax.grid(axis='y',alpha=.2);save(f,'cic_captures')
d=pd.read_csv(D/'M1'/'M1B_matched_coverage.csv')
f,ax=plt.subplots(figsize=(3.5,2.45));x=np.arange(2)
for j,(m,c,l) in enumerate([('Confidence-only matched',blue,'Confidence'),('Conflict-gate matched',teal,'Gate-ranked'),('Integrated LLM',orange,'Integrated LLM')]):
 g=d[d.Method==m].set_index('Model').loc[['qwen2.5_3b','llama3.2_3b']];bar=ax.bar(x+(j-1)*.24,g.Risk_pct,.23,color=c,label=l)
 for b,v in zip(bar,g.Risk_pct):ax.text(b.get_x()+b.get_width()/2,max(v,0)+1,f'{v:.1f}',ha='center',fontsize=7.3)
ax.set(xticks=x,xticklabels=['Qwen 3B (70.5%)','Llama 3B (7.6%)'],ylabel='Matched selective risk (%)',ylim=(0,60));ax.legend(loc='upper center',ncol=3,fontsize=6.8);ax.grid(axis='y',alpha=.2);save(f,'integrated')
