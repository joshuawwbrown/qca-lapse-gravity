"""Run engine worlds exactly (enumeration) or by sampling, in parallel (one process per core)."""
import math
import random
import time
import zlib
from collections import Counter
from multiprocessing import Pool

import numpy as np
from scipy import stats

import setups
from engine import Engine, SampleChooser, enumerate_runs
from thresholds import EXACT_TOL, SAMPLE_Z, NOSIG_P

NPROC = 2
CHUNK = 25000


def _build(spec):
    return getattr(setups, spec['builder'])(*spec.get('args', ()), **spec.get('kwargs', {}))


def _key(eng, rec):
    if eng.inconsistent:
        return ('INCONSISTENT',)
    return rec(eng)


def _seed(tag):
    return zlib.crc32(repr(tag).encode())


def exact(spec):
    """Engine outcome distribution by enumerating every resolution outcome."""
    w, rec = _build(spec)
    opts = spec.get('opts', {})
    cost = dict(peak_amps=0, peak_packets=0, peak_board=0, max_wipe=0, copy_ticks=0, merges=0, leaves=0)

    def mk(ch):
        return Engine(w, ch, metrics=True, **opts)

    def recw(eng):
        cost['peak_amps'] = max(cost['peak_amps'], eng.peak_amps)
        cost['peak_packets'] = max(cost['peak_packets'], eng.peak_packets)
        cost['peak_board'] = max(cost['peak_board'], eng.peak_board)
        cost['max_wipe'] = max([cost['max_wipe']] + eng.wipe_latency)
        cost['copy_ticks'] = max(cost['copy_ticks'], eng.copy_ticks)
        cost['merges'] = max(cost['merges'], eng.n_merges)
        return _key(eng, rec)
    dist, leaves = enumerate_runs(mk, recw)
    cost['leaves'] = leaves
    return dist, cost


def _sample_chunk(args):
    spec, n, seed = args
    w, rec = _build(spec)
    opts = spec.get('opts', {})
    rng = random.Random(seed)
    ch = SampleChooser(rng)
    c = Counter()
    for _ in range(n):
        c[_key(Engine(w, ch, **opts).run(), rec)] += 1
    return c


def sample_many(specs, pool):
    """specs: list of (tag, spec, N).  Returns {tag: Counter}.  Chunks spread over cores."""
    jobs, owners = [], []
    for tag, spec, n in specs:
        k = 0
        while n > 0:
            m = min(CHUNK, n)
            jobs.append((spec, m, _seed((tag, k))))
            owners.append(tag)
            n -= m
            k += 1
    out = {tag: Counter() for tag, _, _ in specs}
    for tag, c in zip(owners, pool.imap(_sample_chunk, jobs, chunksize=1)):
        out[tag].update(c)
    return out


def exact_many(specs, pool):
    res = pool.map(exact, [s for _, s in specs], chunksize=1)
    return {tag: r for (tag, _), r in zip(specs, res)}


# ----------------------------------------------------------------- comparisons
def maxdiff(d, r):
    keys = set(d) | set(r)
    return max(abs(d.get(k, 0.0) - r.get(k, 0.0)) for k in keys)


def sample_check(counts, ref):
    """Worst z-score of sampled frequencies against reference probabilities; any
    occurrence of a reference-impossible outcome is reported as z = inf."""
    n = sum(counts.values())
    worst = 0.0
    for k in set(counts) | set(ref):
        p = ref.get(k, 0.0)
        f = counts.get(k, 0) / n
        if p <= 1e-15:
            if counts.get(k, 0) > 0:
                return math.inf, n
            continue
        p = min(p, 1.0)
        sig = math.sqrt(p * (1 - p) / n)
        if sig > 1e-12:
            worst = max(worst, abs(f - p) / sig)
        elif abs(f - p) > 1e-9:      # p == 1: every run must give this outcome
            return math.inf, n
    return worst, n


def corr(dist, ia=0, ib=1):
    """E = <s_a s_b> over a (sampled or exact) distribution with '+'/'-' entries."""
    tot = sum(dist.values())
    e = 0.0
    for k, p in dist.items():
        if len(k) <= max(ia, ib):      # e.g. ('INCONSISTENT',): contributes 0
            continue
        sa = {'+': 1, '-': -1}.get(k[ia], 0)
        sb = {'+': 1, '-': -1}.get(k[ib], 0)
        e += sa * sb * p
    return e / tot


def corr_sigma(counts, ia=0, ib=1):
    n = sum(counts.values())
    e = corr(counts, ia, ib)
    return math.sqrt(max(1 - e * e, 0) / n)


def chi2_homog(tables):
    """tables: list of Counters over the same outcome alphabet. Returns p-value."""
    keys = sorted(set().union(*[set(t) for t in tables]))
    M = np.array([[t.get(k, 0) for k in keys] for t in tables], float)
    M = M[:, M.sum(0) > 0]
    if M.shape[1] < 2:
        return 1.0
    chi2, p, dof, _ = stats.chi2_contingency(M)
    return float(p)


def pool():
    return Pool(NPROC)
