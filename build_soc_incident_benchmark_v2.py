
import argparse, json, math
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

BENIGN={"benign","benigntraffic","normal","normaltraffic","0","benign_traffic"}

def find_label(cols):
    for c in cols:
        if str(c).strip().lower() in {"label","attack","class"}: return c
    raise ValueError("label column not found")

def is_benign(s): return s.astype(str).str.strip().str.lower().isin(BENIGN)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-root",required=True)
    ap.add_argument("--train-files",type=int,default=50)
    ap.add_argument("--train-samples",type=int,default=2000000)
    ap.add_argument("--n-cases",type=int,default=200)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--out",default="soc_incidents_ciciot2023_v2.jsonl")
    a=ap.parse_args()
    rng=np.random.RandomState(a.seed)
    files=sorted(Path(a.data_root).rglob("Merged*.csv"))
    trf, hof = files[:a.train_files], files[a.train_files:]
    if not hof: raise RuntimeError("No holdout files")
    per=math.ceil(a.train_samples/len(trf))
    parts=[]
    for i,fp in enumerate(trf,1):
        df=pd.read_csv(fp,low_memory=False)
        df.columns=[str(c).strip() for c in df.columns]
        if len(df)>per: df=df.sample(per,random_state=int(rng.randint(0,2**31-1)))
        df["_source_file"]=fp.name; parts.append(df)
        print(f"[train {i:02d}/{len(trf)}] {fp.name}: {len(df):,}")
    train=pd.concat(parts,ignore_index=True)
    if len(train)>a.train_samples: train=train.sample(a.train_samples,random_state=a.seed).reset_index(drop=True)
    lc=find_label(train.columns); y=(~is_benign(train[lc])).astype(int).to_numpy()
    X=train.drop(columns=[lc,"_source_file"],errors="ignore").replace([np.inf,-np.inf],np.nan)
    keep=[]
    for c in X.columns:
        s=pd.to_numeric(X[c],errors="coerce")
        if s.notna().mean()>=.95: X[c]=s; keep.append(c)
    X=X[keep]
    keep=[c for c in X.columns if X[c].notna().sum()>1 and X[c].nunique(dropna=True)>1]
    X=X[keep]
    prep=Pipeline([("imp",SimpleImputer(strategy="median")),("sc",StandardScaler())])
    Xt=prep.fit_transform(X).astype("float32")
    n0=max((y==0).sum(),1); n1=max((y==1).sum(),1)
    model=XGBClassifier(n_estimators=500,max_depth=8,learning_rate=.05,subsample=.8,colsample_bytree=.8,
                        eval_metric="logloss",tree_method="hist",scale_pos_weight=float(n0/n1),
                        random_state=a.seed,n_jobs=-1)
    model.fit(Xt,y)
    top=[keep[i] for i in np.argsort(model.feature_importances_)[::-1][:12]]

    hp=[]
    perh=max(2500, math.ceil(a.n_cases*30/len(hof)))
    for i,fp in enumerate(hof,1):
        df=pd.read_csv(fp,low_memory=False); df.columns=[str(c).strip() for c in df.columns]
        if len(df)>perh: df=df.sample(perh,random_state=int(rng.randint(0,2**31-1)))
        df["_source_file"]=fp.name; hp.append(df)
        print(f"[holdout {i:02d}/{len(hof)}] {fp.name}: {len(df):,}")
    pool=pd.concat(hp,ignore_index=True); hl=find_label(pool.columns); bm=is_benign(pool[hl])
    nb=a.n_cases//2; na=a.n_cases-nb
    sel=pd.concat([pool[bm].sample(nb,random_state=a.seed),pool[~bm].sample(na,random_state=a.seed+1)],
                  ignore_index=True).sample(frac=1,random_state=a.seed).reset_index(drop=True)
    H=pd.DataFrame(index=sel.index)
    for c in keep: H[c]=pd.to_numeric(sel[c],errors="coerce") if c in sel.columns else np.nan
    Xh=prep.transform(H).astype("float32")
    pa=model.predict_proba(Xh)[:,1]; pred=(pa>=.5).astype(int)
    yt=(~is_benign(sel[hl])).astype(int).to_numpy()
    print(json.dumps({"heldout_cases":len(yt),"heldout_accuracy":float(accuracy_score(yt,pred)),
                      "heldout_macro_f1":float(f1_score(yt,pred,average="macro")),
                      "heldout_auroc":float(roc_auc_score(yt,pa))},indent=2))
    with open(a.out,"w",encoding="utf-8") as f:
        for i,row in sel.iterrows():
            ev={}
            for c in top:
                try:
                    v=float(row[c])
                    if np.isfinite(v): ev[c]=v
                except: pass
            rec={"case_id":f"CICIoT2023-HO-{i+1:04d}","source_file":row["_source_file"],
                 "ground_truth":{"binary":"attack" if yt[i] else "benign","attack_label":str(row[hl]).strip()},
                 "detector":{"model":"XGBoost","prediction":"attack" if pred[i] else "benign",
                             "p_attack":float(pa[i]),"confidence":float(max(pa[i],1-pa[i]))},
                 "evidence":ev}
            f.write(json.dumps(rec)+"\n")
    print("Saved:",a.out)

if __name__=="__main__": main()
