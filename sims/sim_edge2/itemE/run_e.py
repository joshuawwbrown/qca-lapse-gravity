"""Item E: an entangled partner, or one arm of an interferometer, inside a core of cells that do not tick.

E0  regression: FrozenEngine on worlds without a core is the plain engine (exact distributions equal).
E1  Mach-Zehnder (sim_quantum.setups.mz_world with its 4-hop detour on the lower arm); the upper arm's cell (4,6) does
    not tick for ticks 6..10: the copy hops in at tick 6, is held for 4 ticks, and leaves at tick 11.  Fringes under each rule against the
    closed form cos^2(phi/2), sin^2(phi/2).
E2  Bell pair (setups.bell_world): Alice's photon passes cell (9,6).  Conditions: no core / core for ticks 2..6 (the
    photon hops in at tick 2) then released / core for good (swallowed) / cell stops ticking at tick 3 with the copy
    already inside (added after the first run).  Bob's full distribution in every condition and for both of Alice's
    settings; CHSH when Alice's photon comes out again.
E3  a stream of pairs whose Alice photons are swallowed for good: what stays on the board and how many questions
    stay open per swallowed packet.
Run: python3 run_e.py -> results/itemE.json, .txt
"""
import json, math, os, random, sys, time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); sys.path.insert(0, ROOT)
import thresholds as TH
sys.modules['edge2_thresholds'] = TH; del sys.modules['thresholds']
sys.path.insert(0, HERE)
from frozen_engine import FrozenEngine  # noqa: E402
from engine import Engine, SampleChooser, enumerate_runs, World, E, W  # noqa: E402
import setups  # noqa: E402

T0 = time.time(); LINES = []
RULES = ('checkin', 'post', 'entry')
RNAME = {'checkin': "baseline: clear when every copy has read", 'post': "(i) conditioned and cleared at posting", 'entry': "(ii) settled on entry"}


def say(s=''):
    LINES.append(s); print(s, flush=True)


def exact(w, rec, rule=None):
    mk = (lambda ch: Engine(w, ch)) if rule is None else (lambda ch: FrozenEngine(w, ch, rule=rule))
    dist, n = enumerate_runs(mk, rec)
    return dist


def tv(d1, d2):
    return 0.5*sum(abs(d1.get(k, 0.0) - d2.get(k, 0.0)) for k in set(d1) | set(d2))


def marg(dist, idx):
    out = defaultdict(float)
    for k, p in dist.items():
        out[k[idx]] += p
    return dict(out)


def corr(dist):
    e = 0.0
    for k, p in dist.items():
        sa = {'+': 1, '-': -1}.get(k[0], 0); sb = {'+': 1, '-': -1}.get(k[1], 0)
        e += sa*sb*p
    return e


def main():
    out = {}
    # ------------------------------------------------------------ E0
    say("== E0. regression: no core -> FrozenEngine must be the plain engine ==")
    worst = 0.0
    for build in (lambda: setups.mz_world(0.7), lambda: setups.mz_world(1.9, delta=4), lambda: setups.bell_world(0.3, ('pol', 0.9), 4, 6),
                  lambda: setups.bell_world(0.0, ('mz', 1.1), 5, 3)):
        w, rec = build(); ref = exact(w, rec)
        for rule in RULES:
            worst = max(worst, max(abs(ref.get(k, 0) - v) for k, v in exact(w, rec, rule).items()), tv(ref, exact(w, rec, rule)))
    say(f"   4 worlds x 3 rules: largest difference in any outcome probability {worst:.1e} (needed <= 1e-12): {'PASS' if worst <= 1e-12 else 'FAIL'}")
    out['regression'] = dict(max_diff=worst, ok=bool(worst <= 1e-12))

    # ------------------------------------------------------------ E1
    say("\n== E1. interferometer arm held for 4 ticks in a core, then released (other arm 4 hops longer) ==")
    phis = [0.0, math.pi/3, math.pi/2, 2*math.pi/3, math.pi]
    say("   rule                                        | P(DE) at phi = 0, 60, 90, 120, 180 deg              | visibility (pre-registered) | max |P - cos^2(phi/2)| | verdict")
    e1 = {}
    for rule in RULES:
        ps = []
        for phi in phis:
            w, rec = setups.mz_world(phi, delta=4); w.frozen = [({(4, 6)}, 6, 11)]
            d = exact(w, rec, rule); ps.append(d.get(('DE',), 0.0))
        V = (max(ps) - min(ps))/(max(ps) + min(ps)); dev = max(abs(p - math.cos(phi/2)**2) for p, phi in zip(ps, phis))
        ok = abs(V - TH.E_VIS[rule]) <= TH.E_EXACT
        e1[rule] = dict(P_DE=ps, visibility=V, predicted=TH.E_VIS[rule], max_dev_from_fringe=dev, as_predicted=bool(ok))
        say(f"   {RNAME[rule]:43s} | " + ", ".join(f"{p:.6f}" for p in ps) + f" | {V:.9f} ({TH.E_VIS[rule]:.0f})              | {dev:.1e}               | {'as predicted' if ok else 'NOT as predicted'}")
    # controls: no core and no detour (plain fringes); detour without core (arms unequal: no fringes)
    w, rec = setups.mz_world(math.pi/3); c1 = exact(w, rec).get(('DE',), 0.0)
    w, rec = setups.mz_world(0.0, delta=4); c2 = exact(w, rec).get(('DE',), 0.0)
    say(f"   controls (plain engine): equal arms, no core, phi = 60 deg: P(DE) = {c1:.6f} (cos^2 = 0.75); detour without the core, phi = 0: P(DE) = {c2:.6f} (0.5: arms unequal)")
    out['interferometer'] = e1

    # ------------------------------------------------------------ E2
    say("\n== E2. Bell pair, Alice's photon meets the core at (9,6); Bob analyses at 22.5 or -22.5 deg ==")
    A_ANG = (0.0, math.pi/4); B_ANG = (math.pi/8, -math.pi/8)
    conds = {'no core': None, 'held 4 ticks then released': [({(9, 6)}, 2, 7)], 'swallowed for good': [({(9, 6)}, 2, None)],
             'caught inside when the cell stops, then released': [({(9, 6)}, 3, 7)]}
    e2 = {}
    say("   rule                                        | Bob's distribution: largest total variation between any two conditions/settings, and from (1/2, 1/2) | CHSH after release (pre-registered) | verdict")
    for rule in RULES:
        bobs = {}; joint = {}
        for cname, fr in conds.items():
            for ia, a in enumerate(A_ANG):
                for ib, b in enumerate(B_ANG):
                    w, rec = setups.bell_world(a, ('pol', b), 8, 3)
                    if fr:
                        w.frozen = fr
                    d = exact(w, rec, rule if fr else None)
                    bobs[(cname, ia, ib)] = marg(d, 1); joint[(cname, ia, ib)] = d
        worst = 0.0
        for ib in range(2):
            ks = [k for k in bobs if k[2] == ib]
            for k1 in ks:
                for k2 in ks:
                    worst = max(worst, tv(bobs[k1], bobs[k2]))
        ref_dev = max(tv(v, {'+': 0.5, '-': 0.5}) for v in bobs.values())
        S = {}
        for cname in ('no core', 'held 4 ticks then released', 'caught inside when the cell stops, then released'):
            Ev = {(ia, ib): corr(joint[(cname, ia, ib)]) for ia in range(2) for ib in range(2)}
            S[cname] = Ev[(0, 0)] + Ev[(0, 1)] + Ev[(1, 0)] - Ev[(1, 1)]
        sw = joint[('swallowed for good', 0, 0)]
        okb = worst <= TH.E_SHIFT_MAX and ref_dev <= TH.E_SHIFT_MAX; oks = abs(S['held 4 ticks then released'] - TH.E_CHSH[rule]) <= 1e-6
        e2[rule] = dict(bob_max_tv=worst, bob_dev_from_half=ref_dev, chsh_no_core=S['no core'], chsh_released=S['held 4 ticks then released'], chsh_predicted=TH.E_CHSH[rule], chsh_caught_inside=S['caught inside when the cell stops, then released'],
                        alice_none_when_swallowed=float(sum(p for k, p in sw.items() if k[0] == 'none')), bob_ok=bool(okb), chsh_as_predicted=bool(oks))
        say(f"   {RNAME[rule]:43s} | {worst:.1e}, {ref_dev:.1e} (needed <= {TH.E_SHIFT_MAX:g}): {'PASS' if okb else 'FAIL'}                                           "
            f"| {S['held 4 ticks then released']:.6f} ({TH.E_CHSH[rule]:.6f})     | {'as predicted' if oks else 'NOT as predicted'}   [control, no core: {S['no core']:.6f}; copy already inside when the cell stops: {S['caught inside when the cell stops, then released']:.6f}]")
    out['bell'] = e2

    # ------------------------------------------------------------ E3
    N = TH.E_STREAM_N
    say(f"\n== E3. stream of {N} pairs, every Alice photon swallowed for good, every Bob photon detected ==")
    say("   rule                                        | at the end: entries still on the board, open questions (>1 amplitude), stale copies, questions kept | per swallowed packet (pre-registered) | growth per packet")
    e3 = {}
    for rule in RULES:
        series = {}
        for n in (N//2, N):
            w = World(30, 14, 30 + 3*n)
            sx, sy = 12, 6
            for k in range(n):
                w.source(3*k, ['photon', 'photon'], {((sx, sy, W, 0), (sx, sy, E, 0)): setups.SQ2, ((sx, sy, W, 1), (sx, sy, E, 1)): setups.SQ2})
            setups.analyser(w, (sx + 3, sy), E, setups.R(-math.pi/8), 'B')
            w.frozen = [({(9, 6)}, 0, None)]
            eng = FrozenEngine(w, SampleChooser(random.Random(TH.SEED)), rule=rule).run()
            series[n] = eng.log[-1]
        t, nb, nopen, ngh, nq = series[N]; t2, nb2, nopen2, ngh2, nq2 = series[N//2]
        per = (nb/N, nopen/N); ok = abs(per[0] - TH.E_OPEN[rule][0]) < 1e-9 and abs(per[1] - TH.E_OPEN[rule][1]) < 1e-9
        e3[rule] = dict(entries=nb, open_questions=nopen, stale_copies=ngh, questions=nq, per_packet=per, predicted=TH.E_OPEN[rule], as_predicted=bool(ok),
                        half_stream=dict(entries=nb2, open_questions=nopen2, stale_copies=ngh2, questions=nq2))
        say(f"   {RNAME[rule]:43s} | {nb}, {nopen}, {ngh}, {nq}                                                                                       | {per[0]:.1f}, {per[1]:.1f} ({TH.E_OPEN[rule][0]}, {TH.E_OPEN[rule][1]}): "
            f"{'as predicted' if ok else 'NOT as predicted'} | with {N//2} pairs: {nb2}, {nopen2}, {ngh2}, {nq2}")
    out['stream'] = e3
    out['runtime_s'] = time.time() - T0
    say(f"\nruntime {out['runtime_s']:.0f} s")
    json.dump(out, open(os.path.join(ROOT, 'results', 'itemE.json'), 'w'), indent=1)
    open(os.path.join(ROOT, 'results', 'itemE.txt'), 'w').write('\n'.join(LINES) + '\n')
    open(os.path.join(ROOT, 'results', 'timing.txt'), 'a').write(f"itemE run_e.py {out['runtime_s']:.0f} s\n")


if __name__ == '__main__':
    main()
