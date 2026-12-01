# AOA: Aggregate-Only Access for Homomorphic IoT Data

Reference prototype, benchmarks and result files accompanying the paper
**"AOA: Aggregate-Only Access for Homomorphic IoT Data"** by Khaled Riad
(Computer Science Department, College of Computer Sciences & Information Technology, King Faisal University, Al-Ahsa, Saudi Arabia).

> **Research prototype only.** The code is written for measuring and checking the scheme, not for production use.
> It is not constant-time, and the parameters have not been run through a lattice estimator.

## Table of contents

1. [Description](#description)
2. [Dataset information](#dataset-information)
3. [Code information](#code-information)
4. [Requirements](#requirements)
5. [Usage instructions](#usage-instructions)
6. [Methodology](#methodology)
7. [Default parameters](#default-parameters)
8. [Citation](#citation)
9. [License](#license)
10. [Contribution guidelines](#contribution-guidelines)

## Description

IoT deployments increasingly store sensor readings under homomorphic encryption so that a cloud can compute on
them. Ordinary access control then has a gap: a reader who may see statistics of a cohort of devices can often
also be given, or can reconstruct, individual readings.

AOA (Aggregate-Only Access) lets authorised readers decrypt the **sum, mean and variance of a cohort of devices**
while no reader, the cloud, or a minority of decryption authorities can obtain an **individual reading**.
The prototype implements the scheme over RLWE with a power-of-two modulus and limb arithmetic, together with
the comparison schemes and experiments reported in the paper.

Main ingredients:

- RLWE encryption with 18-bit limb arithmetic (no big-integer library needed).
- Dealer-free additive key shares held by M decryption authorities.
- Flooded partial decryption, so a single authority's share leaks nothing beyond the permitted aggregate.
- HMAC-SHA-256 tags binding each ciphertext to its device and epoch.
- A laminar cohort tree: queries are only answered for cohorts that are large enough and nest cleanly,
  which blocks differencing attacks.
- Policy checks (reader access list, minimum cohort size, epoch) enforced by every authority.

## Dataset information

No external dataset is required. All inputs are synthetic and generated inside the scripts from fixed random seeds:

- Device readings are uniform integers (default range 0 to 1023) packed into the polynomial slots of each ciphertext.
- Cohorts are built by `build_cells(ndev, k)` from the number of devices and the minimum cohort size `k`.
- `leak.py` uses N = 256 devices and k = 16, with seeded random queries.

Files that are data rather than code:

| File | Content |
|---|---|
| `results/ours.json` | Output of `bench_ours.py`: device, authority and reader timings, noise growth, policy rejection tests, scaling with the number of authorities |
| `results/base_rows.json` | Output of `bench_base.py`: baseline timings at cohort sizes 16, 64, 256, 1024 |
| `results/leak.json` | Output of `leak.py`: differencing and size-restricted-query experiment |
| `p2048.txt` | The 2048-bit MODP prime used by the MCFE and Diffie-Hellman baselines |

The result files are the ones used in the paper. They were measured on a single core of a server-class CPU in a Linux container.

## Code information

```
.
├── aoa.py              # the AOA scheme
├── baselines.py        # comparison schemes
├── bench_ours.py       # benchmarks for AOA
├── bench_base.py       # benchmarks for the baselines
├── leak.py             # differencing / size-restricted-query experiment
├── tests/
│   └── test_aoa.py     # correctness, noise bound, laminar tree, policy rejection
├── results/            # JSON results used in the paper
├── p2048.txt           # 2048-bit MODP prime for the DH-based baselines
├── run_all.sh          # runs tests and all experiments
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

| File | Purpose |
|---|---|
| `aoa.py` | The scheme: parameters, limb arithmetic, key generation with additive key shares, device upload with HMAC tags, ciphertext aggregation, laminar cohort tree, policy-checked partial decryption, combination |
| `baselines.py` | Paillier-2048, PSA with PRF masks, MCFE-DDH-2048 (sum only), and Plain-RLWE (no policy) |
| `bench_ours.py` | Device, authority and reader timings; noise growth; policy rejection tests; scaling with the number of authorities |
| `bench_base.py` | Baseline timings at cohort sizes 16, 64, 256 and 1024 |
| `leak.py` | Differencing and size-restricted-query experiment (N = 256, k = 16) |
| `tests/test_aoa.py` | Six self-checks: single-ciphertext round trip, exact cohort sum, noise far below half of delta, laminar and large cells, valid cell accepted, policy rejections |

## Requirements

- Python 3.10 or later
- NumPy 1.24 or later (listed in `requirements.txt`)

No other packages are needed. The Python standard library provides hashing, HMAC and `unittest`.

## Usage instructions

### 1. Get the code

```bash
git clone https://github.com/khaledxriad/AOA.git
cd AOA
```

### 2. Install the dependency

```bash
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Quick correctness check

```bash
python -m unittest discover -s tests -v
```

This takes about a second and should report six passing tests.

### 4. Reproduce the results

Run everything from the repository root. Each script writes into `results/`.

```bash
python leak.py          # about 15 s, deterministic (fixed seeds)
python bench_ours.py    # a few minutes
python bench_base.py    # a few minutes (Paillier and MCFE key setup dominate)
```

or run the tests and all three experiments in one go:

```bash
bash run_all.sh
```

`leak.py` is seeded and reproduces `results/leak.json` exactly. The timing files depend on the machine, so absolute
numbers will differ. The shape of the results should hold: authority cost grows linearly with cohort size with tag
verification dominating, and transfer cost exceeds computation at every cohort size.

### 5. Minimal example

The snippet below mirrors the setup used in `tests/test_aoa.py`. It generates keys for four devices, uploads one
encrypted vector per device, and collects the uploads.

```python
import numpy as np
from aoa import Params, keygen, device_upload, ct_add

P = Params()                                   # n=4096, log q=108, t=2^32, M=3
rng = np.random.default_rng(5)
pk, auths, keys = keygen(P, rng, ndev=4)

uploads = []
for i in range(4):
    m = rng.integers(0, 1024, P.n)             # synthetic readings
    ct, tags = device_upload(pk, m, i, 1, keys, P, rng)   # device i, epoch 1
    uploads.append((i, ct, tags, m))
```

Partial decryption (`partdec`) and combination (`combine`) are shown end to end, including cohort-tree
construction and policy checks, in `tests/test_aoa.py`.

## Methodology

1. **Setup.** `keygen` samples a common public polynomial and gives each of the M authorities an additive share of
   the secret key; no dealer ever holds the whole key. It also derives per-device MAC keys.
2. **Device upload.** Each device encrypts its reading vector under the joint public key (RLWE, `n` slots,
   plaintext modulus `t = 2^32`) and attaches an HMAC-SHA-256 tag over the ciphertext digest, its index and the epoch.
3. **Aggregation.** The cloud adds the ciphertexts of a cohort (`ct_add`); sums, and with squared uploads also
   variances, are obtained homomorphically.
4. **Cohort tree.** A laminar tree over devices (`Tree`, `build_cells`) fixes which cohorts may be queried.
   Every cell has at least `k` devices and any two cells are either nested or disjoint, so the difference of two
   permitted queries never isolates a small group.
5. **Policy-checked partial decryption.** Each authority verifies the reader's access list, the tags of every
   ciphertext in the cohort, the minimum cohort size and the epoch (`partdec`), then returns its decryption share
   with flooding noise of standard deviation 2^60 added.
6. **Combination.** The reader combines the M shares (`combine`) and decodes the aggregate. `true_noise` checks
   that the remaining noise stays far below half of the scaling factor so decryption is exact.
7. **Evaluation.** `bench_ours.py` and `bench_base.py` compare AOA against Paillier, PSA, MCFE and Plain-RLWE.
   `leak.py` compares size-only and overlap-based query restrictions with AOA under differencing attacks;
   in the stored results the differencing attack isolates individual devices under size-only restriction
   and none under AOA.

## Default parameters

| Set | n | log q | t | sigma | flooding sigma | authorities M |
|---|---|---|---|---|---|---|
| P1 | 4096 | 108 | 2^32 | 3.2 | 2^60 | 3 |
| P2 | 8192 | 216 | 2^32 | 3.2 | 2^60 | 3 |

## Citation

If you use this code or the result files, please cite the associated paper. The paper is under review; the
bibliographic entry will be updated on publication. Machine-readable software metadata is in `CITATION.cff`.

```bibtex
@unpublished{riad2026aoa,
  author = {Riad, Khaled},
  title  = {{AOA}: Aggregate-Only Access for Homomorphic {IoT} Data},
  year   = {2026},
  note   = {Manuscript under review. Code: https://github.com/khaledxriad/AOA}
}
```

## License

Released under the MIT License. See [`LICENSE`](LICENSE).

## Contribution guidelines

This is a research artifact accompanying a paper, so the code is kept stable. Bug reports and questions are
welcome through GitHub issues. For a pull request, please keep changes small, run
`python -m unittest discover -s tests` before submitting, and do not change the files in `results/` unless you
regenerated them with the scripts above and say so in the description.

## Contact

Khaled Riad, kriad@kfu.edu.sa
