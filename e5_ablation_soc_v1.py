
import argparse, copy, json, os, re, time
from collections import defaultdict
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

CONDS=["clean","flipped_detector","low_confidence","internal_conflict"]
SYSTEMS=["detector_only","raw_llm","grounded_no_gate","proposed_gate"]

def perturb(c,cond):
    c=copy.deepcopy(c); d=c["detector"]
    if cond=="flipped_detector":
        d["prediction"]="benign" if d["prediction"]=="attack" else "attack"
        d["p_attack"]=1.0-float(d["p_attack"])
        d["confidence"]=max(float(d["p_attack"]),1.0-float(d["p_attack"]))
    elif cond=="low_confidence":
        d["p_attack"]=0.55 if d["prediction"]=="attack" else 0.45
        d["confidence"]=0.55
    elif cond=="internal_conflict":
        d["prediction"]="benign" if d["prediction"]=="attack" else "attack"
    c["stress_condition"]=cond
    return c

def gate(c,thr):
    d=c["detector"]; p=float(d["p_attack"]); pred=d["prediction"]; conf=float(d["confidence"])
    if (pred=="attack" and p<0.5) or (pred=="benign" and p>=0.5):
        return False
    if conf<thr:return False
    return True

def prompt(c,raw=False):
    ctx={"flow_features":c.get("evidence",{})} if raw else {"detector":c["detector"],"flow_features":c.get("evidence",{})}
    return ("You are a SOC reasoning engine. Use only the supplied evidence. "
            "Return JSON only, no markdown or extra text. Choose exactly one decision: benign or attack. "
            "supported_features must contain only exact names from flow_features. "
            "Required keys: decision, summary, supported_features, uses_detector.\nCONTEXT:\n"
            +json.dumps(ctx,separators=(",",":")))

def extract(t):
    t=t.strip(); t=re.sub(r"^```(?:json)?\s*","",t,flags=re.I); t=re.sub(r"\s*```$","",t)
    try:return json.loads(t)
    except: pass
    s=t.find("{")
    if s<0:return None
    depth=0; ins=False; esc=False
    for i,ch in enumerate(t[s:],s):
        if ins:
            if esc: esc=False
            elif ch=="\\": esc=True
            elif ch=='"': ins=False
        else:
            if ch=='"': ins=True
            elif ch=="{": depth+=1
            elif ch=="}":
                depth-=1
                if depth==0:
                    try:return json.loads(t[s:i+1])
                    except:return None
    return None

def verify(o,c,raw=False):
    if not isinstance(o,dict):return False
    if str(o.get("decision","")).lower() not in {"benign","attack"}:return False
    sf=o.get("supported_features",[])
    if not isinstance(sf,list):return False
    if any(x not in c.get("evidence",{}) for x in sf):return False
    if not isinstance(o.get("uses_detector",None),bool):return False
    if raw and o["uses_detector"]:return False
    return True

def gen(model,tok,p,max_new):
    msgs=[{"role":"system","content":"Output one compact JSON object only."},{"role":"user","content":p}]
    txt=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    inp=tok(txt,return_tensors="pt"); t0=time.perf_counter()
    with torch.inference_mode():
        out=model.generate(**inp,max_new_tokens=max_new,do_sample=False,use_cache=True,pad_token_id=tok.eos_token_id)
    return tok.decode(out[0,inp["input_ids"].shape[1]:],skip_special_tokens=True),time.perf_counter()-t0

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cases",required=True)
    ap.add_argument("--model",default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--max-base-cases",type=int,default=20)
    ap.add_argument("--threads",type=int,default=8)
    ap.add_argument("--threshold",type=float,default=.8)
    ap.add_argument("--max-new-tokens",type=int,default=256)
    ap.add_argument("--out",default="soc_ablation_v1.jsonl")
    a=ap.parse_args()
    torch.set_num_threads(a.threads); os.environ["TOKENIZERS_PARALLELISM"]="false"
    print("Loading:",a.model)
    tok=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.float32,low_cpu_mem_usage=True); model.eval()
    base=[json.loads(x) for x in open(a.cases,encoding="utf-8") if x.strip()][:a.max_base_cases]
    cases=[perturb(c,k) for c in base for k in CONDS]
    out=[]

    for sys in SYSTEMS:
        print("\n===",sys,"===")
        st=defaultdict(lambda:{"n":0,"correct":0,"abst":0,"verified":0,"calls":0,"lat":0.0})
        for i,c in enumerate(cases,1):
            cond=c["stress_condition"]; gt=c["ground_truth"]["binary"]; s=st[cond]; s["n"]+=1
            called=False; lat=0.0; abst=False; ok=True
            if sys=="detector_only":
                pred=c["detector"]["prediction"]
            elif sys=="proposed_gate" and not gate(c,a.threshold):
                pred="abstain"; abst=True
            else:
                raw=(sys=="raw_llm")
                r,lat=gen(model,tok,prompt(c,raw),a.max_new_tokens); called=True
                o=extract(r); pred=str(o.get("decision","")).lower() if isinstance(o,dict) else ""
                ok=verify(o,c,raw)
            if pred==gt:s["correct"]+=1
            if abst:s["abst"]+=1
            if ok:s["verified"]+=1
            if called:s["calls"]+=1; s["lat"]+=lat
            out.append({"system":sys,"condition":cond,"case_id":c["case_id"],"ground_truth":gt,
                        "predicted":pred,"abstain":abst,"verified":ok,"llm_called":called,"latency_s":lat})
            print(f"[{i:03d}/{len(cases)}] {cond:<18} gt={gt:<6} pred={pred:<7} abstain={abst}")
        for cond in CONDS:
            s=st[cond]; n=s["n"]; calls=s["calls"]
            sm={"system":sys,"condition":cond,"cases":n,"accuracy_all_cases":s["correct"]/n,
                "abstention_rate":s["abst"]/n,"verification_rate":s["verified"]/n,
                "llm_call_rate":calls/n,"mean_llm_latency_s":s["lat"]/calls if calls else 0.0}
            print("SUMMARY:",json.dumps(sm,indent=2)); out.append({"summary":sm})
    with open(a.out,"w",encoding="utf-8") as f:
        for r in out:f.write(json.dumps(r)+"\n")
    print("Saved:",a.out)

if __name__=="__main__":main()
