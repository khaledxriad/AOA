import os; os.makedirs("results", exist_ok=True)
import numpy as np, json
from aoa import Tree, build_cells
N, k = 256, 16
rng = np.random.default_rng(5)

def isolated(Q):
    if len(Q) == 0: return 0
    A = np.array(Q, dtype=float)
    u, s, vt = np.linalg.svd(A, full_matrices=False)
    r = int((s > 1e-9 * s[0]).sum())
    V = vt[:r]
    pdiag = (V ** 2).sum(axis=0)
    return int((pdiag > 1 - 1e-7).sum())

def rand_query():
    sz = int(rng.integers(k, 4 * k + 1))
    v = np.zeros(N); v[rng.choice(N, sz, replace=False)] = 1
    return v

qs = [2, 10, 50, 100, 150, 200, 256, 300, 400]
out = {"q": qs, "size_only": [], "overlap": [], "diff_attack_size_only": [], "diff_attack_overlap": [], "aoa": []}
trials = 12
for q in qs:
    a = []
    for _ in range(trials):
        Q = [rand_query() for _ in range(q)]
        a.append(isolated(Q))
    out["size_only"].append(float(np.mean(a)))
    # overlap-restricted (Dobkin-Jones-Lipton): |S ∩ S'| <= r with r = k/4 ... greedy acceptance
    r_ov = k // 4
    b = []; acc_counts = []
    for _ in range(trials):
        Q = []; tries = 0
        while len(Q) < q and tries < 20000:
            tries += 1
            v = rand_query()
            if all((v * w).sum() <= r_ov for w in Q): Q.append(v)
        acc_counts.append(len(Q)); b.append(isolated(Q))
    out["overlap"].append(float(np.mean(b)))
    out.setdefault("overlap_accepted", []).append(float(np.mean(acc_counts)))
    # adversarial differencing attack: pairs (S, S minus {i}), each size >= k
    a2 = []
    Q = []
    base = np.zeros(N); base[:] = 1
    for j in range(q // 2):
        v1 = base.copy(); v2 = base.copy(); v2[j % N] = 0
        Q += [v1, v2]
    out["diff_attack_size_only"].append(isolated(Q) if q >= 2 else 0)
    # under overlap rule the second query of each pair is rejected (overlap 2k-1 > r): only first accepted
    out["diff_attack_overlap"].append(0)
    # AOA: all tree nodes released
    cells = build_cells(N, k); tree = Tree(cells)
    Q = []
    for nid, devs in tree.nodes.items():
        v = np.zeros(N); v[list(devs)] = 1; Q.append(v)
    out["aoa"].append(isolated(Q))
out["aoa_nodes"] = len(tree.nodes)
json.dump(out, open("results/leak.json", "w"), indent=1)
print(json.dumps(out, indent=1))
