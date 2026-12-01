"""Self-checks for the AOA prototype. Run from the repository root:  python -m unittest discover -s tests -v"""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from aoa import (Params, keygen, encrypt, device_upload, ct_add, partdec, combine,
                 true_noise, Tree, build_cells, PolicyError)

P = Params()          # n=4096, log q=108, t=2^32, M=3


def setup(ndev, epoch=1, seed=5, readings=1024):
    rng = np.random.default_rng(seed)
    pk, auths, keys = keygen(P, rng, ndev=ndev)
    pool = []
    for i in range(ndev):
        m = rng.integers(0, readings, P.n)
        ct, tags = device_upload(pk, m, i, epoch, keys, P, rng)
        pool.append((i, ct, tags, m))
    return rng, pk, auths, keys, pool


class TestCorrectness(unittest.TestCase):
    def test_single_ciphertext_roundtrip(self):
        rng, pk, auths, keys, _ = setup(0)
        m = rng.integers(0, 1024, P.n)
        ct = encrypt(pk, m, P, rng)
        ds = [partdec(A, None, None, None, 0, None, [(0, ct, None)], 1, P, check=False)[1] for A in auths]
        self.assertTrue(np.array_equal(combine(ct, ds, P), m % P.t))

    def test_cohort_sum_exact(self):
        k = 64
        rng, pk, auths, keys, pool = setup(k)
        tree = Tree([list(range(k))]); node = tree.root
        acl = {"r": {node}}
        outs = [partdec(A, tree, acl, "r", 1, node,
                        [(i, pool[i][1], pool[i][2][A.j]) for i in range(k)], 16, P) for A in auths]
        cs = outs[0][0]
        total = sum(p[3] for p in pool) % P.t
        self.assertTrue(np.array_equal(combine(cs, [o[1] for o in outs], P), total))

    def test_noise_far_below_half_delta(self):
        rng, pk, auths, keys, _ = setup(0)
        ms = [rng.integers(0, 1024, P.n) for _ in range(100)]
        agg = ct_add([encrypt(pk, x, P, rng) for x in ms], P)
        e = true_noise(auths, agg, sum(ms), P)
        self.assertLess(int(np.abs(e).max()), 2 ** 24)   # paper bound B(100) is about 2^17


class TestTree(unittest.TestCase):
    def test_cells_are_large_and_laminar(self):
        for ndev, k in ((256, 16), (1000, 32), (100, 7)):
            cells = build_cells(ndev, k)
            self.assertTrue(all(len(c) >= k for c in cells))
            self.assertEqual(sorted(sum(cells, [])), list(range(ndev)))
            tree = Tree(cells)
            sets = list(tree.nodes.values())
            for a in sets:
                for b in sets:
                    self.assertTrue(a <= b or b <= a or not (a & b))   # laminar


class TestPolicy(unittest.TestCase):
    def setUp(self):
        self.rng, self.pk, self.auths, self.keys, self.pool = setup(64)
        self.tree = Tree(build_cells(64, 16))
        self.cnode = ("c", 0)
        self.acl = {"analyst": {self.cnode, self.tree.root}, "guest": set()}
        self.A = self.auths[0]

    def items(self, ids):
        return [(i, self.pool[i][1], self.pool[i][2][0]) for i in ids]

    def call(self, reader, node, items, epoch=1):
        return partdec(self.A, self.tree, self.acl, reader, epoch, node, items, 16, P)

    def test_valid_cell(self):
        self.call("analyst", self.cnode, self.items(sorted(self.tree.nodes[self.cnode])))

    def test_rejections(self):
        cell = sorted(self.tree.nodes[self.cnode])
        bad_tag = self.items(cell); bad_tag[0] = (bad_tag[0][0], bad_tag[0][1], bytes(32))
        dup = self.items(cell); dup[1] = dup[0]
        cases = {
            "single device": ("analyst", self.cnode, self.items([0]), 1),
            "k-1 subset": ("analyst", self.cnode, self.items(cell[:-1]), 1),
            "node not in tree": ("analyst", ("x", 1), self.items(list(range(20))), 1),
            "no ACL entry": ("guest", self.cnode, self.items(cell), 1),
            "forged tag": ("analyst", self.cnode, bad_tag, 1),
            "duplicate device": ("analyst", self.cnode, dup, 1),
            "epoch replay": ("analyst", self.cnode, self.items(cell), 2),
        }
        for name, (reader, node, its, ep) in cases.items():
            with self.subTest(name):
                with self.assertRaises(PolicyError):
                    self.call(reader, node, its, ep)


if __name__ == "__main__":
    unittest.main()
