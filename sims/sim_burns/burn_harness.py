"""Exact enumeration and seeded sampling of burn worlds on 2 cores, plus pooled statistics."""
import math
import multiprocessing as mp
import random
import zlib
from collections import Counter

import numpy as np
from scipy import stats

import _paths  # noqa: F401
from engine import SampleChooser, enumerate_runs
import burn_setups
from burn_engine import BurnEngine
from burn_thresholds import SEED_BASE, POOL_MIN_EXPECTED, POOL_MIN_COLUMN

NPROC = 2
CHUNK = 5000


def spec(builder, opts=None, **kw):
    return dict(builder=builder, kwargs=kw, opts=opts or {})


def _build(sp):
    return getattr(burn_setups, sp['builder'])(**sp['kwargs'])


def _seed(tag, k):
    return zlib.crc32(repr((SEED_BASE, tag, k)).encode())


def exact(sp):
    """Engine outcome distribution by enumerating every burn and detector outcome."""
    w, rec = _build(sp)
    dist, leaves = enumerate_runs(lambda ch: BurnEngine(w, ch, **sp['opts']), lambda e: rec(e, None))
    return dist, leaves


def _chunk(args):
    sp, n, seed = args
    w, rec = _build(sp)
    rng = random.Random(seed)
    ch = SampleChooser(rng)
    noise = random.Random(seed ^ 0x5F5F5F5F)      # meter read noise: its own stream
    c = Counter()
    for _ in range(n):
        c[rec(BurnEngine(w, ch, **sp['opts']).run(), noise)] += 1
    return c


def sample_many(jobs, pool):
    """jobs: list of (tag, spec, N) -> {tag: Counter}."""
    tasks, owners = [], []
    for tag, sp, n in jobs:
        k = 0
        while n > 0:
            m = min(CHUNK, n)
            tasks.append((sp, m, _seed(tag, k)))
            owners.append(tag)
            n -= m
            k += 1
    out = {tag: Counter() for tag, _, _ in jobs}
    for tag, c in zip(owners, pool.imap(_chunk, tasks, chunksize=1)):
        out[tag].update(c)
    return out


def exact_many(jobs, pool):
    res = pool.map(exact, [sp for _, sp in jobs], chunksize=1)
    return {tag: r for (tag, _), r in zip(jobs, res)}


def pool():
    return mp.get_context('fork').Pool(NPROC)


# ----------------------------------------------------------------- statistics
def marginal(dist, idx):
    """Marginal over key positions idx (tuple of ints)."""
    out = {}
    for k, p in dist.items():
        kk = tuple(k[i] for i in idx)
        out[kk] = out.get(kk, 0) + p
    return out


def maxdiff(d, r):
    return max(abs(d.get(k, 0.0) - r.get(k, 0.0)) for k in set(d) | set(r))


def tv(d1, d2):
    return 0.5 * sum(abs(d1.get(k, 0.0) - d2.get(k, 0.0)) for k in set(d1) | set(d2))


def pooled_z(counts, ref):
    """Worst |z| of sampled frequencies vs reference probabilities over outcomes sorted by key,
    adjacent outcomes pooled until the expected count is >= POOL_MIN_EXPECTED.  An outcome the
    reference forbids (p = 0) returns inf if it ever occurs."""
    n = sum(counts.values())
    for k in counts:
        if ref.get(k, 0.0) <= 0.0:
            return math.inf, n
    keys = sorted(ref)
    groups, cp, cc = [], 0.0, 0
    for k in keys:
        cp += ref[k]
        cc += counts.get(k, 0)
        if cp * n >= POOL_MIN_EXPECTED:
            groups.append((cp, cc))
            cp, cc = 0.0, 0
    if cp > 0 or cc > 0:
        if groups:
            p0, c0 = groups.pop()
            groups.append((p0 + cp, c0 + cc))
        else:
            groups.append((cp, cc))
    worst = 0.0
    for p, c in groups:
        p = min(p, 1.0)
        sig = math.sqrt(p * (1 - p) / n)
        if sig > 1e-12:
            worst = max(worst, abs(c / n - p) / sig)
    return worst, n


def pooled_chi2(tables):
    """Chi-square homogeneity p-value across conditions for a many-valued reading; adjacent
    bins (sorted) pooled until the column total is >= POOL_MIN_COLUMN."""
    keys = sorted(set().union(*[set(t) for t in tables]))
    cols, cur = [], np.zeros(len(tables))
    for k in keys:
        cur = cur + np.array([t.get(k, 0) for t in tables], float)
        if cur.sum() >= POOL_MIN_COLUMN:
            cols.append(cur)
            cur = np.zeros(len(tables))
    if cur.sum() > 0:
        if cols:
            cols[-1] = cols[-1] + cur
        else:
            cols.append(cur)
    M = np.array(cols).T
    if M.shape[1] < 2:
        return 1.0, M.shape[1]
    chi2, p, dof, _ = stats.chi2_contingency(M)
    return float(p), M.shape[1]


def tv_sampled(c1, c2):
    """TV distance between two sampled histograms and a delta-method standard error."""
    n1, n2 = sum(c1.values()), sum(c2.values())
    d, var = 0.0, 0.0
    for k in set(c1) | set(c2):
        f1, f2 = c1.get(k, 0) / n1, c2.get(k, 0) / n2
        d += abs(f1 - f2)
        var += f1 * (1 - f1) / n1 + f2 * (1 - f2) / n2
    return 0.5 * d, 0.5 * math.sqrt(var)
