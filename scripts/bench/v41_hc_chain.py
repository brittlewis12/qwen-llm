#!/usr/bin/env python3
"""Reduce a v41_prefill_census paired-hc-bundle dispatch capture to the affected mHC chain
(collapse, hidden-width rms norm, attention finite, mHC post); pairs with thermal >= 2 are dropped;
the first pair is warmup. usage: v41_hc_chain.py RAW.jsonl [warmup_pairs]"""
import json,sys,statistics,math
rows=[json.loads(l) for l in open(sys.argv[1])]
cells={r["rep"]:r for r in rows if r["kind"]=="cell"}
ex=[r for r in rows if r["kind"]=="exact"]
assert all(r["exact"] for r in ex) and len(ex)==len(cells)
chain={}
for r in rows:
    if r["kind"]!="dispatch": continue
    rep=r["rep"];k=r["row"]["kernel"];ms=r["row"]["gpu_ns"]/1e6
    c=dict(r.get("constants",[])).get(0,[0])
    name=None
    if k=="kernel_deepseek_v4_hc_collapse_batch" or k=="kernel_deepseek_v41_hc_collapse_norm_rows": name="collapse"
    elif k=="kernel_rms_norm_mul_rows_f32" and c[0]==5120: name="rms"
    elif k=="kernel_deepseek_v41_attention_finite" and c[0]==20971520: name="finite"
    elif k.startswith("kernel_deepseek_v4_hc_post_batch") or k=="kernel_deepseek_v41_hc_post_batch_finite": name="post"
    if name:
        d=chain.setdefault(rep,{"collapse":0,"rms":0,"finite":0,"post":0});d[name]+=ms
reps=sorted(cells);kept=[];dropped=[]
for a,b in zip(reps[0::2],reps[1::2]):
    if cells[a]["policy"]!="baseline": a,b=b,a
    sa=sum(chain[a].values());sb=sum(chain[b].values())
    th=(cells[a]["thermal"],cells[b]["thermal"])
    rec=(a,b,sa,sb,sa/sb,chain[a],chain[b],th)
    (dropped if max(th)>=2 else kept).append(rec)
for p in kept+dropped:
    print("DROPPED(thermal 2)" if p in dropped else "pair","reps %d/%d base %.2f cand %.2f ratio %.3f saved %.2f"%(p[0],p[1],p[2],p[3],p[4],p[2]-p[3]),{k:round(v,2) for k,v in p[5].items()},{k:round(v,2) for k,v in p[6].items()},"thermal",p[7])
warm=int(sys.argv[2]) if len(sys.argv)>2 else 1
k=[p for p in kept if p[0]//2>=warm and p[1]//2>=warm]
if k: print("retained",len(k),"mean base %.2f cand %.2f ratio %.3f saved %.2f ms"%(statistics.mean(p[2] for p in k),statistics.mean(p[3] for p in k),statistics.mean(p[2] for p in k)/statistics.mean(p[3] for p in k),statistics.mean(p[2]-p[3] for p in k)))
