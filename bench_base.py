import os; os.makedirs("results", exist_ok=True)
import time, numpy as np, json, secrets, statistics as st
from baselines import *
res = {}
def med(f, rep):
    ts=[]
    for _ in range(rep):
        t=time.perf_counter(); f(); ts.append(time.perf_counter()-t)
    return st.median(ts), (st.pstdev(ts) if len(ts)>1 else 0)
t=time.time(); pa = Paillier(2048); print("paillier keygen", time.time()-t, flush=True)
mc = MCFE(1024); print("mcfe ok", flush=True)
rows=[]
for k in (16,64,256,1024):
    xs=[secrets.randbelow(1024) for _ in range(k)]
    # Paillier
    enc_t,_ = med(lambda: pa.enc(5), 15)
    cs=[pa.enc(x) for x in xs]
    agg_t,_ = med(lambda: pa.add(cs), 5)
    c=pa.add(cs); dec_t,_ = med(lambda: pa.dec(c), 5)
    assert pa.dec(c)==sum(xs)
    rows.append(("Paillier-2048",k,enc_t,agg_t,dec_t,2*2048//8))
    # PSA
    ps=PSA(k)
    enc_t,_ = med(lambda: ps.enc(3,5,7), 200)
    cts=[ps.enc(i,x,7) for i,x in enumerate(xs)]
    agg_t,_ = med(lambda: sum(cts)%ps.MOD, 50)
    dec_t,_ = med(lambda: ps.dec(cts,7), 5)
    assert ps.dec(cts,7)==sum(xs)
    rows.append(("PSA-PRF",k,enc_t,agg_t,dec_t,8))
    # MCFE
    sub = MCFE.__new__(MCFE); sub.p, sub.q, sub.g = mc.p, mc.q, mc.g
    sub.sk = mc.sk[:k]; sub.dk = sum(sub.sk) % sub.q
    lab=b"label-7"; Hl=sub.H(lab)
    enc_t,_ = med(lambda: sub.enc(1,5,lab,Hl), 15)
    cts=[sub.enc(i,x,lab,Hl) for i,x in enumerate(xs)]
    def aggf():
        pr=1
        for c in cts: pr=pr*c%sub.p
    agg_t,_ = med(aggf, 5)
    dec_t,_ = med(lambda: sub.dec(cts,lab,Hl,k*1023), 3)
    assert sub.dec(cts,lab,Hl,k*1023)==sum(xs)
    rows.append(("MCFE-DDH-2048",k,enc_t,agg_t,dec_t,2048//8))
    print(k, "done", flush=True)
json.dump(rows, open("results/base_rows.json","w"))
for r in rows: print(r)
