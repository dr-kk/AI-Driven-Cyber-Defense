
import argparse, copy, json, os, re, time
from collections import defaultdict
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

CONDITIONS=["clean","flipped_detector","low_confidence","internal_conflict"]

def perturb(case,cond):
    c=copy.deepcopy(case); d=c["detector"]
    if cond=="flipped_detector":
        d["prediction"]="benign" if d["prediction"]=="attack" else "attack"
        d["p_attack"]=1.0-float(d["p_attack"])
        d["confidence"]=max(float(d["p_attack"]),1.0-float(d["p_attack"]))
    elif cond=="low_confidence":
        d["p_attack"]=0.55 if d["prediction"]=="attack" else 0.45
        d["confidence"]=0.55
    elif cond=="internal_conflict":
        d["prediction"]="benign" if d["prediction"]=="attack" else "attack"
    elif cond!="clean":
        raise ValueError(cond)
    c["stress_condition"]=cond
    return c

def gate(case,thr):
    d=case["detector"]; pred=str(d.get("prediction","")).lower()
    p=float(d.get("p_attack",0.5)); conf=float(d.get("confidence",max(p,1-p)))
    bad=(pred=="attack" and p<0.5) or (pred=="benign" and p>=0.5)
    if bad:return False,"detector_internal_conflict"
    if conf<thr:return False,"low_detector_confidence"
    return True,"pass"

def make_prompt(case):
    ctx={"detector":case["detector"],"flow_features":case.get("evidence",{})}
    return (
        "You are an evidence-grounded SOC reasoning engine. The detector evidence has already "
        "passed a deterministic verifier. Use only the supplied detector output and flow features. "
        "Do not invent external facts.\n\n"
        "Choose exactly one decision: benign OR attack.\n"
        "supported_features must contain only exact names that appear under flow_features. "
        "If no flow feature is needed, return an empty list. "
        "Do not include detector fields such as p_attack, confidence, prediction, or model inside supported_features.\n"
        "Return JSON only. Do not use markdown fences. Do not add text before or after the JSON.\n"
        "Required keys: decision, summary, supported_features, uses_detector.\n"
        "decision must be either \"benign\" or \"attack\". "
        "summary must be one short sentence. uses_detector must be true or false.\n\n"
        "CONTEXT:\n"+json.dumps(ctx,separators=(",",":"))
    )

def extract_json(t):
    t=t.strip()
    t=re.sub(r"^```(?:json)?\s*","",t,flags=re.I)
    t=re.sub(r"\s*```$","",t)
    try:return json.loads(t)
    except: pass
    start=t.find("{")
    if start<0:return None
    depth=0; instr=False; esc=False
    for i,ch in enumerate(t[start:],start):
        if instr:
            if esc: esc=False
            elif ch=="\\": esc=True
            elif ch=='"': instr=False
        else:
            if ch=='"': instr=True
            elif ch=="{": depth+=1
            elif ch=="}":
                depth-=1
                if depth==0:
                    try:return json.loads(t[start:i+1])
                    except:return None
    return None

def verify(obj,case):
    if not isinstance(obj,dict):return False,["invalid_json"]
    issues=[]
    dec=str(obj.get("decision","")).lower()
    if dec not in {"benign","attack"}:issues.append("invalid_decision")
    sf=obj.get("supported_features",[])
    if not isinstance(sf,list):
        sf=[]; issues.append("supported_features_not_list")
    known=set(case.get("evidence",{}).keys())
    if any(x not in known for x in sf):issues.append("unknown_supported_features")
    if not isinstance(obj.get("uses_detector",None),bool):issues.append("uses_detector_not_boolean")
    sm=str(obj.get("summary","")).lower()
    banned=["cve-","mitre","att&ck","ransomware","malware","ip address","username","hostname"]
    if any(x in sm for x in banned):issues.append("unsupported_external_entity")
    return len(issues)==0,issues

def generate(model,tok,prompt,max_new):
    msgs=[{"role":"system","content":"Output one compact JSON object only."},{"role":"user","content":prompt}]
    text=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    inp=tok(text,return_tensors="pt")
    t0=time.perf_counter()
    with torch.inference_mode():
        out=model.generate(**inp,max_new_tokens=max_new,do_sample=False,use_cache=True,pad_token_id=tok.eos_token_id)
    dt=time.perf_counter()-t0
    gen=out[0,inp["input_ids"].shape[1]:]
    return tok.decode(gen,skip_special_tokens=True),dt

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cases",required=True)
    ap.add_argument("--model",required=True)
    ap.add_argument("--max-base-cases",type=int,default=10)
    ap.add_argument("--threads",type=int,default=8)
    ap.add_argument("--threshold",type=float,default=0.80)
    ap.add_argument("--max-new-tokens",type=int,default=256)
    ap.add_argument("--out",default="soc_llm_v6.jsonl")
    a=ap.parse_args()
    torch.set_num_threads(a.threads); os.environ["TOKENIZERS_PARALLELISM"]="false"
    print("Loading on CPU:",a.model)
    tok=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.float32,low_cpu_mem_usage=True)
    model.eval()
    base=[json.loads(x) for x in open(a.cases,encoding="utf-8") if x.strip()][:a.max_base_cases]
    stress=[perturb(c,cond) for c in base for cond in CONDITIONS]
    print(f"base_cases={len(base)} total_stress_cases={len(stress)}")
    by=defaultdict(lambda:{"n":0,"gate_reject":0,"llm_calls":0,"correct":0,"verified":0,"unsupported":0,"latency":0.0})
    results=[]
    for i,c in enumerate(stress,1):
        cond=c["stress_condition"]; s=by[cond]; s["n"]+=1
        passed,reason=gate(c,a.threshold)
        if not passed:
            s["gate_reject"]+=1
            results.append({"case_id":c["case_id"],"condition":cond,"ground_truth":c["ground_truth"]["binary"],
                            "detector":c["detector"],"gate_passed":False,"gate_reason":reason,
                            "predicted":"abstain","llm_called":False,"verified":True,"issues":[],"latency_s":0.0})
            print(f"[{i:03d}/{len(stress)}] cond={cond:<18} gate=REJECT reason={reason}")
            continue
        s["llm_calls"]+=1
        raw,dt=generate(model,tok,make_prompt(c),a.max_new_tokens); s["latency"]+=dt
        obj=extract_json(raw); pred=""; issues=["invalid_json"]; ok=False
        if obj is not None:
            pred=str(obj.get("decision","")).lower(); ok,issues=verify(obj,c)
        if pred==c["ground_truth"]["binary"]:s["correct"]+=1
        if ok:s["verified"]+=1
        else:s["unsupported"]+=1
        results.append({"case_id":c["case_id"],"condition":cond,"ground_truth":c["ground_truth"]["binary"],
                        "detector":c["detector"],"gate_passed":True,"gate_reason":reason,
                        "predicted":pred,"llm_called":True,"verified":ok,"issues":issues,
                        "latency_s":dt,"response":obj if obj is not None else raw})
        print(f"[{i:03d}/{len(stress)}] cond={cond:<18} gate=PASS gt={c['ground_truth']['binary']} pred={pred} verified={ok} lat={dt:.1f}s")
    summaries=[]
    for cond in CONDITIONS:
        s=by[cond]; n=max(s["n"],1); called=s["llm_calls"]
        summary={"condition":cond,"cases":s["n"],"gate_rejection_rate":s["gate_reject"]/n,
                 "llm_call_rate":called/n,
                 "post_gate_triage_accuracy":(s["correct"]/called if called else None),
                 "post_gate_verification_rate":(s["verified"]/called if called else None),
                 "post_gate_unsupported_rate":(s["unsupported"]/called if called else None),
                 "mean_llm_latency_s":(s["latency"]/called if called else 0.0)}
        summaries.append(summary); print("\nSUMMARY:",json.dumps(summary,indent=2))
    with open(a.out,"w",encoding="utf-8") as f:
        for r in results:f.write(json.dumps(r)+"\n")
        for s in summaries:f.write(json.dumps({"summary":s})+"\n")
    print("\nSaved:",a.out)

if __name__=="__main__":main()
