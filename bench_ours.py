import os; os.makedirs("results", exist_ok=True)
import time, json, statistics as st, hashlib, numpy as np
from aoa import *

def med(f, rep):
    ts=[]
    for _ in range(rep):
        t=time.perf_counter(); f(); ts.append(time.perf_counter()-t)
    return st.median(ts)*1e3, (st.pstdev(ts)*1e3 if rep>1 else 0.0)   # ms

out = {}
# ---------- parameter sets ----------
PS = {"P1": Params(n=4096, logq=108, logt=32, M=3), "P2": Params(n=8192, logq=216, logt=32, M=3)}
rng = np.random.default_rng(7)
dev = []
for name, P in PS.items():
    pk, auths, keys = keygen(P, rng, ndev=4)
    m = rng.integers(0, 1024, P.n)
    enc_ms, enc_sd = med(lambda: encrypt(pk, m, P, rng), 20)
    ct = encrypt(pk, m, P, rng)
    dig_ms,_ = med(lambda: ct_digest(ct), 20)
    tag_ms,_ = med(lambda: [mac(keys[(0, j)], 0, 1, ct_digest(ct)) for j in range(P.M)], 20)
    ctb = 2 * P.n * P.logq // 8
    dev.append(dict(name=name, n=P.n, logq=P.logq, enc_ms=enc_ms, enc_sd=enc_sd, digest_ms=dig_ms, tag_ms=tag_ms, ct_bytes=ctb))
    print(dev[-1], flush=True)
out["device"] = dev

# ---------- noise growth vs cohort size (P1) ----------
P = PS["P1"]; rng = np.random.default_rng(11)
pk, auths, keys = keygen(P, rng, ndev=0)
noise = []
Nmax = 4096
agg1 = np.zeros((P.L, P.n), dtype=np.int64); agg2 = np.zeros((P.L, P.n), dtype=np.int64); tot = np.zeros(P.n, dtype=np.int64)
marks = {1,16,64,256,1024,4096}
for i in range(1, Nmax+1):
    m = rng.integers(0, 1024, P.n); ct = encrypt(pk, m, P, rng)
    agg1 += ct[0]; agg2 += ct[1]; tot += m
    if i in marks:
        c = (normalize(agg1.copy(), P), normalize(agg2.copy(), P))
        e = true_noise(auths, c, tot % P.t, P)
        ds = [partdec(A, None, None, None, 0, None, [(0,(c[0],c[1]),None)], 1, P, check=False)[1] for A in auths]
        ok = bool(np.array_equal(combine(c, ds, P), tot % P.t))
        noise.append(dict(Nc=i, max=int(np.abs(e).max()), std=float(e.std()), ok=ok))
        print(noise[-1], flush=True)
out["noise"] = noise

# ---------- authority cost vs cohort size ----------
rng = np.random.default_rng(21)
pk, auths, keys = keygen(P, rng, ndev=1024)
base_cells = []
cost = []
pool = []
for i in range(1024):
    m = rng.integers(0, 1024, P.n)
    ct, tags = device_upload(pk, m, i, 5, keys, P, rng)
    pool.append((i, ct, tags, m))
print("uploads ready", flush=True)
for k in (8, 16, 32, 64, 128, 256, 512, 1024):
    cells = [list(range(k))]
    tree = Tree(cells)
    node = tree.root
    acl = {"analyst": {node}}
    A = auths[0]
    items = [(i, pool[i][1], pool[i][2][0]) for i in range(k)]
    # time breakdown
    t0 = time.perf_counter()
    for (i, ct, tag) in items:
        _ = mac(A.mac_keys[i], i, 5, ct_digest(ct))
    t_verify = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter(); cs = ct_add([it[1] for it in items], P); t_sum = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter(); _ = mul_small(cs[0], A.s, P); t_pd = (time.perf_counter() - t0) * 1e3
    total, sd = med(lambda: partdec(A, tree, acl, "analyst", 5, node, items, 8, P), 3)
    # full flow check
    dsl = []
    for Aj in auths:
        itj = [(i, pool[i][1], pool[i][2][Aj.j]) for i in range(k)]
        cs, d = partdec(Aj, tree, acl, "analyst", 5, node, itj, 8, P)
        dsl.append(d)
    t0 = time.perf_counter(); res = combine(cs, dsl, P); t_comb = (time.perf_counter() - t0) * 1e3
    exp = sum(pool[i][3] for i in range(k)) % P.t
    ok = bool(np.array_equal(res, exp))
    cost.append(dict(k=k, verify_ms=t_verify, sum_ms=t_sum, pd_ms=t_pd, total_ms=total, total_sd=sd, combine_ms=t_comb, ok=ok,
                     xfer_bytes=k*(2*P.n*P.logq//8 + 32)))
    print(cost[-1], flush=True)
out["authority"] = cost

# ---------- policy rejection tests ----------
cells = build_cells(256, 16)
tree = Tree(cells)
cnode = ("c", 0)
acl = {"analyst": {cnode, tree.root}, "guest": set()}
A = auths[0]
def items_for(ids, tamper=None):
    its = [(i, pool[i][1], pool[i][2][0]) for i in ids]
    return its
tests = []
def run(name, f):
    try:
        f(); tests.append((name, "ACCEPTED"))
    except PolicyError as e:
        tests.append((name, "rejected: " + str(e)))
cell0 = tree.nodes[cnode]
run("valid cell cohort", lambda: partdec(A, tree, acl, "analyst", 5, cnode, items_for(sorted(cell0)), 16, P))
run("single device (k=1) request", lambda: partdec(A, tree, acl, "analyst", 5, cnode, items_for([0]), 16, P))
run("subset of a cell (k-1 devices)", lambda: partdec(A, tree, acl, "analyst", 5, cnode, items_for(sorted(cell0)[:-1]), 16, P))
run("cohort not in the tree", lambda: partdec(A, tree, acl, "analyst", 5, ("x", 1), items_for(list(range(20))), 16, P))
run("reader without ACL entry", lambda: partdec(A, tree, acl, "guest", 5, cnode, items_for(sorted(cell0)), 16, P))
bad = items_for(sorted(cell0)); bad[0] = (bad[0][0], bad[0][1], bytes(32))
run("forged tag on one ciphertext", lambda: partdec(A, tree, acl, "analyst", 5, cnode, bad, 16, P))
bad = items_for(sorted(cell0)); bad[1] = (bad[1][0], pool[bad[1][0]][1], bad[1][2])
c1 = bad[2][1][0].copy(); c1[0, 0] ^= 1
bad[2] = (bad[2][0], (c1, bad[2][1][1]), bad[2][2])
run("modified ciphertext (1 bit)", lambda: partdec(A, tree, acl, "analyst", 5, cnode, bad, 16, P))
dup = items_for(sorted(cell0)); dup[1] = dup[0]
run("duplicated device ciphertext (weight 2)", lambda: partdec(A, tree, acl, "analyst", 5, cnode, dup, 16, P))
run("replay of epoch-5 tags in epoch 6", lambda: partdec(A, tree, acl, "analyst", 6, cnode, items_for(sorted(cell0)), 16, P))
run("valid root request (256 devices)", lambda: partdec(A, tree, acl, "analyst", 5, tree.root, items_for(list(range(256))), 16, P))
out["policy_tests"] = tests
for t in tests: print(t)

# ---------- decryption of individual ciphertext attempt (what authority never outputs) ----------
# ---------- scaling with number of authorities M (P1, k=64) ----------
msc = []
for M in (1, 3, 5, 7):
    Pm = Params(n=4096, logq=108, logt=32, M=M)
    rng = np.random.default_rng(100+M)
    pkm, am, km = keygen(Pm, rng, ndev=64)
    ups = []
    for i in range(64):
        m = rng.integers(0, 1024, Pm.n); ct, tg = device_upload(pkm, m, i, 1, km, Pm, rng); ups.append((i, ct, tg, m))
    tr = Tree([list(range(64))]); nd = tr.root; ac = {"r": {nd}}
    per = []; dsl = []
    for Aj in am:
        its = [(i, ct, tg[Aj.j]) for (i, ct, tg, m) in ups]
        t0 = time.perf_counter(); cs, d = partdec(Aj, tr, ac, "r", 1, nd, its, 8, Pm); per.append((time.perf_counter()-t0)*1e3); dsl.append(d)
    t0 = time.perf_counter(); res = combine(cs, dsl, Pm); tc = (time.perf_counter()-t0)*1e3
    ok = bool(np.array_equal(res, sum(u[3] for u in ups) % Pm.t))
    msc.append(dict(M=M, per_auth_ms=float(np.mean(per)), combine_ms=tc, ok=ok, resp_bytes=Pm.n*Pm.logq//8*M))
    print(msc[-1], flush=True)
out["M"] = msc
json.dump(out, open("results/ours.json", "w"), indent=1)
