#!/usr/bin/env python3
"""Reduce a v41_prefill_census paired-producer-f16 dispatch capture to the affected chain
(wide PV + the width-4096 group_rows + the F32->F16 convert that follows it); first pair is warmup.
usage: v41_producer_f16_chain.py RAW.jsonl"""
import json,sys,statistics,math
rows=[json.loads(l) for l in open(sys.argv[1])]
cells={r["rep"]:r for r in rows if r["kind"]=="cell"}
ex=[r for r in rows if r["kind"]=="exact"]
assert all(r["exact"] for r in ex) and len(ex)==len(cells)
chain={}
last=None
for r in rows:
    if r["kind"]!="dispatch": continue
    rep=r["rep"];k=r["row"]["kernel"];ms=r["row"]["gpu_ns"]/1e6
    c=dict(r.get("constants",[]))
    aff=False
    if "pv_tensor64_wide_rope" in k: aff=True
    elif k.endswith("group_rows") and c.get(0,[0])[0]==4096: aff=True
    elif k.endswith("scatter_offset_f32_to_f16") and last and last[0]==rep and last[1]: aff=True
    last=(rep,aff and k.endswith("group_rows"))
    if aff:
        d=chain.setdefault(rep,{"pv":0,"group":0,"scatter":0})
        d["pv" if "pv_" in k else "group" if "group" in k else "scatter"]+=ms
reps=sorted(cells)
pairs=[]
for a,b in zip(reps[0::2],reps[1::2]):
    if cells[a]["policy"]!="baseline": a,b=b,a
    sa=sum(chain[a].values());sb=sum(chain[b].values())
    pairs.append((a,b,sa,sb,sa/sb,chain[a],chain[b],cells[a]["thermal"],cells[b]["thermal"]))
for p in pairs: print("pair reps %d/%d base %.2f cand %.2f ratio %.3f"%p[:5],{k:round(v,2) for k,v in p[5].items()},{k:round(v,2) for k,v in p[6].items()},"thermal",p[7],p[8])
kept=pairs[1:]
print("retained",len(kept),"geomean ratio %.3f mean ratio %.3f"%(math.exp(statistics.mean(math.log(p[4]) for p in kept)),statistics.mean(p[2] for p in kept)/statistics.mean(p[3] for p in kept)),"mean base %.2f cand %.2f"%(statistics.mean(p[2] for p in kept),statistics.mean(p[3] for p in kept)))
