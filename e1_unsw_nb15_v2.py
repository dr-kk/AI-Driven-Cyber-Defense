
import argparse, json, random, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def load_data(root):
    root=Path(root)
    tr=next(iter(sorted(root.rglob("*training-set*.csv"))),None)
    te=next(iter(sorted(root.rglob("*testing-set*.csv"))),None)
    if tr and te:
        a=pd.read_csv(tr,low_memory=False); b=pd.read_csv(te,low_memory=False)
        a["_split"]="train"; b["_split"]="test"
        return pd.concat([a,b],ignore_index=True), True
    fs=sorted(root.rglob("*.csv"))
    if not fs: raise FileNotFoundError(root)
    return pd.concat([pd.read_csv(f,low_memory=False) for f in fs],ignore_index=True), False

def prepare(df):
    df.columns=[str(c).strip() for c in df.columns]
    if "label" not in [c.lower() for c in df.columns]: raise ValueError("label column missing")
    lc=next(c for c in df.columns if c.lower()=="label")
    y=pd.to_numeric(df[lc],errors="coerce").fillna(0).astype(int).to_numpy()
    split=df["_split"] if "_split" in df.columns else None
    X=df.drop(columns=[lc,"attack_cat","id","_split"],errors="ignore").copy()
    return X,y,split

def split_data(X,y,split,mode,seed):
    if mode=="official":
        if split is None: raise ValueError("official split files not found")
        mt=np.asarray(split=="train"); me=np.asarray(split=="test")
        Xall=X.loc[mt].reset_index(drop=True); yall=y[mt]
        Xte=X.loc[me].reset_index(drop=True); yte=y[me]
        Xtr,Xva,ytr,yva=train_test_split(
            Xall,yall,test_size=.15,random_state=seed,stratify=yall,shuffle=True
        )
        return (Xtr.reset_index(drop=True),ytr),(Xva.reset_index(drop=True),yva),(Xte,yte)
    if mode=="stratified":
        Xtr,Xtmp,ytr,ytmp=train_test_split(X,y,test_size=.30,random_state=seed,stratify=y)
        Xva,Xte,yva,yte=train_test_split(Xtmp,ytmp,test_size=.5,random_state=seed,stratify=ytmp)
        return (Xtr,ytr),(Xva,yva),(Xte,yte)
    n=len(X); a=int(.7*n); b=int(.85*n)
    return (X.iloc[:a],y[:a]),(X.iloc[a:b],y[a:b]),(X.iloc[b:],y[b:])

def transform(train,val,test):
    Xtr,ytr=train; Xva,yva=val; Xte,yte=test
    nums=[c for c in Xtr.columns if pd.api.types.is_numeric_dtype(Xtr[c])]
    cats=[c for c in Xtr.columns if c not in nums]
    pre=ColumnTransformer([
        ("num",Pipeline([("imp",SimpleImputer(strategy="median")),("sc",StandardScaler())]),nums),
        ("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),cats)
    ])
    return (pre.fit_transform(Xtr).astype("float32"),ytr),(pre.transform(Xva).astype("float32"),yva),(pre.transform(Xte).astype("float32"),yte)

def metrics(y,p,s):
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return {"accuracy":accuracy_score(y,p),"precision":precision_score(y,p,zero_division=0),"recall":recall_score(y,p,zero_division=0),
            "f1_binary":f1_score(y,p,zero_division=0),"f1_macro":f1_score(y,p,average="macro",zero_division=0),
            "f1_weighted":f1_score(y,p,average="weighted",zero_division=0),"fpr":fp/max(fp+tn,1),
            "tp":int(tp),"tn":int(tn),"fp":int(fp),"fn":int(fn),"auroc":roc_auc_score(y,s)}

class CNNLSTM(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.c=nn.Sequential(nn.Conv1d(1,32,3,padding=1),nn.ReLU(),nn.Conv1d(32,64,3,padding=1),nn.ReLU())
        self.l=nn.LSTM(64,64,batch_first=True); self.f=nn.Linear(64,1)
    def forward(self,x):
        z=self.c(x.unsqueeze(1)).transpose(1,2); z,_=self.l(z); return self.f(z[:,-1]).squeeze(-1)

class Transformer(nn.Module):
    def __init__(self,d):
        super().__init__(); e=32
        self.v=nn.Linear(1,e); self.pos=nn.Parameter(torch.zeros(1,d,e))
        layer=nn.TransformerEncoderLayer(e,4,e*4,.1,batch_first=True,norm_first=True)
        self.enc=nn.TransformerEncoder(layer,1); self.n=nn.LayerNorm(e); self.f=nn.Linear(e,1)
    def forward(self,x):
        z=self.v(x.unsqueeze(-1))+self.pos[:,:x.size(1)]
        return self.f(self.n(self.enc(z).mean(1))).squeeze(-1)

def train_nn(model,train,val,test,epochs,batch,lr,device):
    Xtr,ytr=train; Xva,yva=val; Xte,yte=test
    pw=torch.tensor([max((ytr==0).sum(),1)/max((ytr==1).sum(),1)],dtype=torch.float32,device=device)
    crit=nn.BCEWithLogitsLoss(pos_weight=pw); opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    dl=DataLoader(TensorDataset(torch.from_numpy(Xtr),torch.from_numpy(ytr.astype("float32"))),batch_size=batch,shuffle=True)
    vd=DataLoader(TensorDataset(torch.from_numpy(Xva),torch.from_numpy(yva.astype("float32"))),batch_size=batch*2)
    td=DataLoader(TensorDataset(torch.from_numpy(Xte),torch.from_numpy(yte.astype("float32"))),batch_size=batch*2)
    model.to(device); best=-1; state=None
    for ep in range(1,epochs+1):
        model.train(); losses=[]
        for xb,yb in dl:
            xb,yb=xb.to(device),yb.to(device); opt.zero_grad(set_to_none=True)
            loss=crit(model(xb),yb); loss.backward(); opt.step(); losses.append(loss.item())
        model.eval(); yy=[]; pp=[]
        with torch.no_grad():
            for xb,yb in vd:
                q=torch.sigmoid(model(xb.to(device))).cpu().numpy()
                yy.extend(yb.numpy().astype(int)); pp.extend((q>=.5).astype(int))
        mf=f1_score(yy,pp,average="macro",zero_division=0); print(f"epoch={ep:02d} loss={np.mean(losses):.5f} val_macro_f1={mf:.5f}")
        if mf>best: best=mf; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state); model.to(device).eval(); yy=[]; pp=[]; ss=[]; t=time.perf_counter()
    with torch.no_grad():
        for xb,yb in td:
            q=torch.sigmoid(model(xb.to(device))).cpu().numpy()
            yy.extend(yb.numpy().astype(int)); ss.extend(q); pp.extend((q>=.5).astype(int))
    return np.array(yy),np.array(pp),np.array(ss),time.perf_counter()-t

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-root",required=True); ap.add_argument("--model",required=True,choices=["rf","xgb","cnn_lstm","transformer"])
    ap.add_argument("--split",default="official",choices=["official","stratified","temporal"])
    ap.add_argument("--epochs",type=int,default=8); ap.add_argument("--batch-size",type=int,default=512); ap.add_argument("--lr",type=float,default=1e-3); ap.add_argument("--seed",type=int,default=42)
    a=ap.parse_args(); seed_all(a.seed)
    df,off=load_data(a.data_root); X,y,sp=prepare(df)
    print(f"samples={len(y):,} raw_features={X.shape[1]} attack_rate={y.mean():.4f} official_files={off}")
    tr,va,te=split_data(X,y,sp,a.split,a.seed)
    print(f"split={a.split} train={len(tr[1]):,}({tr[1].mean():.4f}) val={len(va[1]):,}({va[1].mean():.4f}) test={len(te[1]):,}({te[1].mean():.4f})")
    if a.split=="official":
        print("official_protocol=train/val carved only from official training; full official test untouched")
    tr,va,te=transform(tr,va,te); Xtr,ytr=tr; Xte,yte=te; print("encoded_features=",Xtr.shape[1])
    t0=time.perf_counter()
    if a.model=="rf":
        m=RandomForestClassifier(n_estimators=300,class_weight="balanced_subsample",n_jobs=-1,random_state=a.seed,max_features="sqrt")
        m.fit(Xtr,ytr); p=m.predict(Xte); s=m.predict_proba(Xte)[:,1]; yy=yte
    elif a.model=="xgb":
        n0=max((ytr==0).sum(),1); n1=max((ytr==1).sum(),1)
        m=XGBClassifier(n_estimators=500,max_depth=8,learning_rate=.05,subsample=.8,colsample_bytree=.8,eval_metric="logloss",tree_method="hist",scale_pos_weight=float(n0/n1),random_state=a.seed,n_jobs=-1)
        m.fit(Xtr,ytr); p=m.predict(Xte); s=m.predict_proba(Xte)[:,1]; yy=yte
    else:
        dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        m=CNNLSTM(Xtr.shape[1]) if a.model=="cnn_lstm" else Transformer(Xtr.shape[1])
        yy,p,s,_=train_nn(m,tr,va,te,a.epochs,a.batch_size,a.lr,dev)
    out=metrics(yy,p,s); out.update({"model":a.model,"split":a.split,"seed":a.seed,"n_samples":len(y),"encoded_features":Xtr.shape[1],"seconds":time.perf_counter()-t0})
    print(json.dumps(out,indent=2))
if __name__=="__main__": main()
