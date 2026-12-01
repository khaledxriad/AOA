"""Prototype of the Aggregate-Only Access (AOA) scheme over RLWE (power-of-two modulus, limb arithmetic)."""
import hashlib, hmac, struct, time
import numpy as np

LB = 18                      # limb width in bits
MASK = (1 << LB) - 1

class Params:
    def __init__(self, n=4096, logq=108, logt=32, sigma=3.2, flood_log=60, M=3):
        assert logq % LB == 0
        self.n, self.logq, self.logt = n, logq, logt
        self.L = logq // LB
        self.sigma = sigma
        self.flood_sigma = float(2 ** flood_log)
        self.flood_log = flood_log
        self.M = M
        self.delta_bits = logq - logt
        self.t = 1 << logt

def normalize(x, P):
    """x: (L,n) int64 unnormalised limbs -> limbs in [0,2^LB), value reduced mod q."""
    L = P.L
    for l in range(L - 1):
        c = x[l] >> LB
        x[l] &= MASK
        x[l + 1] += c
    top_bits = P.logq - LB * (L - 1)
    x[L - 1] &= (1 << top_bits) - 1
    return x

def zeros(P):
    return np.zeros((P.L, P.n), dtype=np.int64)

def add(a, b, P):
    return normalize(a + b, P)

def sub(a, b, P):
    return normalize(a - b, P)

def from_small(v, P):
    """signed int64 vector (|v|<2^63) -> limb representation of v mod q."""
    out = zeros(P)
    for l in range(P.L):
        sh = LB * l
        if sh < 63:
            out[l] = (v >> sh) & MASK
        else:
            out[l] = np.where(v < 0, MASK, 0)
    top_bits = P.logq - LB * (P.L - 1)
    out[P.L - 1] &= (1 << top_bits) - 1
    return out

def mul_small(a, r, P):
    """negacyclic product a*r mod (x^n+1, q) with r a small signed integer vector."""
    n = P.n
    fr = np.fft.rfft(r.astype(np.float64), 2 * n)
    out = zeros(P)
    for l in range(P.L):
        fa = np.fft.rfft(a[l].astype(np.float64), 2 * n)
        c = np.rint(np.fft.irfft(fa * fr, 2 * n)).astype(np.int64)
        out[l] = c[:n] - c[n:]
    return normalize(out, P)

def rand_uniform(P, rng):
    out = zeros(P)
    for l in range(P.L):
        out[l] = rng.integers(0, 1 << LB, P.n, dtype=np.int64)
    top_bits = P.logq - LB * (P.L - 1)
    out[P.L - 1] &= (1 << top_bits) - 1
    return out

def ternary(P, rng):
    return rng.integers(-1, 2, P.n).astype(np.int64)

def gauss(P, rng, sigma=None):
    s = P.sigma if sigma is None else sigma
    return np.rint(rng.normal(0, s, P.n)).astype(np.int64)

def encode(m, P):
    """m: int64 vector in [0,t) -> Delta*m as limbs."""
    out = zeros(P)
    l0, sh = divmod(P.delta_bits, LB)
    out[l0] = (m.astype(np.int64) << sh)
    return normalize(out, P)

def decode(v, P):
    """round(v/Delta) mod t, v normalised limbs."""
    h = zeros(P)
    l0, sh = divmod(P.delta_bits - 1, LB)   # add Delta/2
    h[l0] = 1 << sh
    v = normalize(v + h, P)
    l0, sh = divmod(P.delta_bits, LB)
    res = np.zeros(P.n, dtype=np.int64)
    got = 0
    l = l0
    while got < P.logt:
        take = min(LB - (sh if l == l0 else 0), P.logt - got)
        piece = v[l] >> (sh if l == l0 else 0)
        piece &= (1 << take) - 1
        res |= piece << got
        got += take
        l += 1
    return res

def centered_small(v, P):
    """interpret normalised limbs as small signed (|.|<2^53) integers."""
    val = v[0] + (v[1] << LB) + (v[2] << (2 * LB))
    top = v[P.L - 1] >> (P.logq - LB * (P.L - 1) - 1)    # sign bit of q-residue
    return np.where(top == 1, val - (1 << (3 * LB)), val)

# ---------------- scheme ----------------
class Authority:
    def __init__(self, j, P, a, rng, mac_keys=None):
        self.j, self.P = j, P
        self.s = ternary(P, rng)
        e = gauss(P, rng)
        self.b = add(mul_small(a, -self.s, P), from_small(e, P), P)   # b_j = -a s_j + e_j
        self.mac_keys = mac_keys or {}
        self.seed = rng.bytes(32)

def keygen(P, rng, ndev=0):
    a = rand_uniform(P, rng)
    auths = [Authority(j, P, a, rng) for j in range(P.M)]
    b = zeros(P)
    for A in auths:
        b = add(b, A.b, P)
    pk = (a, b)
    # device <-> authority MAC keys
    keys = {}
    for i in range(ndev):
        for A in auths:
            k = rng.bytes(32)
            keys[(i, A.j)] = k
            A.mac_keys[i] = k
    return pk, auths, keys

def ct_digest(ct):
    return hashlib.sha256(ct[0].astype(np.int32).tobytes() + ct[1].astype(np.int32).tobytes()).digest()

def mac(key, i, epoch, digest):
    return hmac.new(key, b"ct" + struct.pack(">QQ", i, epoch) + digest, hashlib.sha256).digest()

def encrypt(pk, m, P, rng):
    a, b = pk
    r = ternary(P, rng)
    c1 = add(mul_small(a, r, P), from_small(gauss(P, rng), P), P)
    c2 = add(add(mul_small(b, r, P), from_small(gauss(P, rng), P), P), encode(m, P), P)
    return (c1, c2)

def device_upload(pk, m, i, epoch, keys, P, rng):
    ct = encrypt(pk, m, P, rng)
    d = ct_digest(ct)
    tags = [mac(keys[(i, j)], i, epoch, d) for j in range(P.M)]
    return ct, tags

def ct_add(cts, P):
    c1 = np.zeros((P.L, P.n), dtype=np.int64); c2 = np.zeros((P.L, P.n), dtype=np.int64)
    for x, y in cts:
        c1 += x; c2 += y
    return (normalize(c1, P), normalize(c2, P))

class PolicyError(Exception):
    pass

class Tree:
    """Laminar cohort tree: leaves are cells (lists of device ids), internal nodes are unions."""
    def __init__(self, cells, fanout=4):
        self.nodes = {}
        self.parent = {}
        level = []
        for ci, c in enumerate(cells):
            nid = ("c", ci)
            self.nodes[nid] = frozenset(c)
            level.append(nid)
        depth = 0
        while len(level) > 1:
            depth += 1
            nxt = []
            for g in range(0, len(level), fanout):
                kids = level[g:g + fanout]
                nid = ("n%d" % depth, g // fanout)
                self.nodes[nid] = frozenset().union(*[self.nodes[k] for k in kids])
                for k in kids: self.parent[k] = nid
                nxt.append(nid)
            level = nxt
        self.root = level[0]

def build_cells(ndev, k):
    """Partition devices 0..ndev-1 into cells of size >=k (sizes k..2k-1)."""
    m = max(1, ndev // k)
    base, extra = divmod(ndev, m)
    cells, p = [], 0
    for c in range(m):
        sz = base + (1 if c < extra else 0)
        cells.append(list(range(p, p + sz))); p += sz
    return cells

def partdec(auth, tree, acl, reader, epoch, node, items, kmin, P, *, check=True):
    """items: list of (i, ct, tag). Returns (c1_sum, c2_sum, d_j)."""
    if check:
        if node not in tree.nodes: raise PolicyError("node not in tree")
        if node not in acl.get(reader, ()): raise PolicyError("reader not authorized")
        ids = [it[0] for it in items]
        if len(set(ids)) != len(ids): raise PolicyError("duplicate device")
        if frozenset(ids) != tree.nodes[node]: raise PolicyError("cohort mismatch")
        if len(ids) < kmin: raise PolicyError("cohort too small")
        for (i, ct, tag) in items:
            if not hmac.compare_digest(mac(auth.mac_keys[i], i, epoch, ct_digest(ct)), tag):
                raise PolicyError("bad tag")
    cs = ct_add([it[1] for it in items], P)
    # deterministic flooding noise derived from PRF(seed, epoch, node)
    seed = hashlib.sha256(auth.seed + struct.pack(">Q", epoch) + repr(node).encode()).digest()
    frng = np.random.default_rng(int.from_bytes(seed[:16], "big"))
    E = np.rint(frng.normal(0, P.flood_sigma, P.n)).astype(np.int64)
    d = add(mul_small(cs[0], auth.s, P), from_small(E, P), P)
    return cs, d

def combine(cs, ds, P):
    v = cs[1]
    for d in ds: v = add(v, d, P)
    return decode(v, P)

def true_noise(auths, ct, m_total, P):
    s = sum(A.s for A in auths)
    v = add(ct[1], mul_small(ct[0], s, P), P)
    v = sub(v, encode(m_total, P), P)
    return centered_small(v, P)
