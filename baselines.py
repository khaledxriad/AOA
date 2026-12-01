import hashlib, secrets, subprocess, re, time, os
import numpy as np

# ---------- Paillier ----------
def is_probable_prime(n, k=20):
    if n < 4: return n in (2, 3)
    if n % 2 == 0: return False
    for sp in (3,5,7,11,13,17,19,23,29,31,37):
        if n % sp == 0: return n == sp
    d, s = n - 1, 0
    while d % 2 == 0: d //= 2; s += 1
    for _ in range(k):
        a = secrets.randbelow(n - 3) + 2
        x = pow(a, d, n)
        if x in (1, n - 1): continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1: break
        else: return False
    return True

def gen_prime(bits):
    while True:
        c = secrets.randbits(bits) | (1 << (bits - 1)) | 1
        if is_probable_prime(c, 12): return c

class Paillier:
    def __init__(self, bits=2048):
        p = gen_prime(bits // 2); q = gen_prime(bits // 2)
        self.n = p * q; self.n2 = self.n ** 2
        self.lam = (p - 1) * (q - 1)
        self.mu = pow(self.lam, -1, self.n)
        self.bits = bits
    def enc(self, m):
        r = secrets.randbelow(self.n - 1) + 1
        return ((1 + m * self.n) % self.n2) * pow(r, self.n, self.n2) % self.n2
    def add(self, cs):
        out = 1
        for c in cs: out = out * c % self.n2
        return out
    def dec(self, c):
        u = pow(c, self.lam, self.n2)
        return ((u - 1) // self.n) * self.mu % self.n

# ---------- PSA with hash masks (Shi et al. style, additive group Z_{2^64}) ----------
class PSA:
    MOD = 1 << 64
    def __init__(self, k):
        self.keys = [secrets.token_bytes(32) for _ in range(k)]
        # aggregator key = -sum of device keys, realised as integer seeds
        self.seeds = [int.from_bytes(h, "big") % self.MOD for h in self.keys]
        self.agg = (-sum(self.seeds)) % self.MOD
    def mask(self, key, t):
        return int.from_bytes(hashlib.sha256(key + t.to_bytes(8, "big")).digest()[:8], "big")
    def enc(self, i, x, t):
        return (x + self.mask(self.keys[i], t)) % self.MOD
    # NOTE: classical PSA uses H(t)^{sk_i}; we use a PRF-mask variant whose aggregator key shares sum to zero:
    # masks r_i = PRF(K_i,t) and r_0 = -sum r_i is derived by a trusted dealer per label; here the dealer
    # step is included in 'agg_key' timing below.
    def agg_key(self, t):
        return (-sum(self.mask(k, t) for k in self.keys)) % self.MOD
    def dec(self, cts, t):
        return (sum(cts) + self.agg_key(t)) % self.MOD

# ---------- DDH multi-client FE for sums (simplified, Chotard et al. style) ----------
def modp2048():
    return int(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "p2048.txt")).read().strip(), 16)

class MCFE:
    def __init__(self, k):
        self.p = modp2048(); self.q = (self.p - 1) // 2; self.g = 4
        self.sk = [secrets.randbelow(self.q) for _ in range(k)]
        self.dk = sum(self.sk) % self.q
    def H(self, label):
        h = int.from_bytes(hashlib.sha512(label).digest() * 4, "big") % self.p
        return pow(h, 2, self.p)
    def enc(self, i, x, label, Hl):
        return pow(self.g, x, self.p) * pow(Hl, self.sk[i], self.p) % self.p
    def dec(self, cts, label, Hl, bound):
        prod = 1
        for c in cts: prod = prod * c % self.p
        target = prod * pow(Hl, -self.dk, self.p) % self.p
        # baby-step giant-step for dlog in [0,bound]
        m = int(bound ** 0.5) + 1
        tab = {}; cur = 1
        for j in range(m): tab[cur] = j; cur = cur * self.g % self.p
        factor = pow(self.g, -m, self.p); gamma = target
        for i in range(m + 1):
            if gamma in tab: return i * m + tab[gamma]
            gamma = gamma * factor % self.p
        raise ValueError("dlog fail")
