"""Production runs for Plan C.  Usage: python3 run_all.py [job names ...]   (no names = everything)

Jobs run two at a time (2 cores) under a memory budget; each writes out/jobs/<name>.json when it is done and is
skipped if that file exists.  Snapshot graphs live in out/snap/ and are deleted by clean().  Wall time per job is
appended to out/timing.log.  analyse.py turns the job files into the tables and plots.
"""
import json, os, subprocess, sys, threading, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); SNAP = os.path.join(OUT, "snap"); JOBS = os.path.join(OUT, "jobs")
PLAN_A = os.path.join(HERE, "..", "sim_growth")
MEM_BUDGET = 6.3          # GB
os.makedirs(SNAP, exist_ok=True); os.makedirs(JOBS, exist_ok=True)
sys.path.insert(0, HERE)
from meshlib import (read_start, bisect_level, vertex_graph_edges, write_graph, write_ids, red_level, dual_graph_edges, centroids)


def sh(cmd, threads=1, **kw):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=env, **kw)
    if r.returncode:
        raise RuntimeError(f"{' '.join(str(c) for c in cmd)}\n{r.stderr[-2000:]}")
    return r


def grow(start, prefix, *args):
    r = sh([f"{HERE}/grow", f"{OUT}/{start}.start", f"{SNAP}/{prefix}", *args])
    return [json.loads(l) for l in r.stdout.strip().split("\n")], r.stderr.strip()


def measure(graph, lm, spectral=True):
    r = sh([f"{HERE}/measure", graph, lm, "seed=7", "balls=16", "edges=20000", f"spectral={int(spectral)}", "smax=32"])
    return json.loads(r.stdout)


def measure_pair(prefix, idx):
    return {"vertex": measure(f"{SNAP}/{prefix}_{idx}.vg", f"{SNAP}/{prefix}_{idx}.lm"), "dual": measure(f"{SNAP}/{prefix}_{idx}.dg", f"{SNAP}/{prefix}_{idx}.dlm")}


def fronts(graph, coords, box, centre, *args, threads=1):
    r = sh([f"{HERE}/fronts", graph, coords, f"box={box}", "centre=" + ",".join(str(c) for c in centre), *args], threads=threads)
    return json.loads(r.stdout)


def spacing(box, ntets):
    return box * (6.0 / ntets) ** (1.0 / 3.0)


# ------------------------------------------------------------------ jobs
def job_grow_k3():
    snaps, err = grow("kuhn3", "k3", "snaps=6,9,12,15,16,17,18", f"lm={OUT}/kuhn3.lmpos", "coords=1")
    return {"levels": [6, 9, 12, 15, 16, 17, 18], "snaps": snaps, "stderr": err}


def job_t0(start, levels):
    """T0: full consistency check (neighbour symmetry, shared faces match, Euler characteristic) at every level."""
    def f():
        snaps, err = grow(start, "t0" + start, "snaps=" + ",".join(str(l) for l in range(levels + 1)), "check=1", "vg=0", "dg=0")
        return {"snaps": [{k: s[k] for k in ("u", "tets", "vertices", "edges", "euler", "checked", "max_depth", "max_ring")} for s in snaps], "stderr": err}
    return f


def job_meas_k3(idx):
    return lambda: measure_pair("k3", idx)


K3C = {"vg": (1.0, 1.0, 1.0), "dg": (1.01, 1.02, 1.03)}      # source: a corner vertex / the tetrahedron next to it


def job_fronts_k3(idx, ntets, which, sig_a, threads=1):
    def f():
        ext = "vx" if which == "vg" else "tx"; a = spacing(3.0, ntets); out = {"a": a, "sigma_a": sig_a}
        g, c = f"{SNAP}/k3_{idx}.{which}", f"{SNAP}/k3_{idx}.{ext}"
        if sig_a == 4:
            out["hop"] = fronts(g, c, 3.0, K3C[which], "mode=hop", "rfrac=0.15,0.3")
        out["wave"] = fronts(g, c, 3.0, K3C[which], "mode=wave", f"sigma={sig_a * a}", "rec=4,6,8", threads=threads)
        return out
    return f


def job_grow_p():
    snaps, err = grow("poisson", "p", "snaps=0,3,6,9", f"lm={OUT}/poisson.lmpos", "coords=1")
    return {"levels": [0, 3, 6, 9], "snaps": snaps, "stderr": err}


PCENTRES = [(0.5, 0.5, 0.5), (0.2, 0.7, 0.4), (0.8, 0.3, 0.9)]


def job_fronts_p(idx, ntets, which):
    def f():
        ext = "vx" if which == "vg" else "tx"; a = spacing(1.0, ntets); g, c = f"{SNAP}/p_{idx}.{which}", f"{SNAP}/p_{idx}.{ext}"
        out = {"a": a, "hop": [], "wave_4a": [], "wave_8a": []}
        for ctr in PCENTRES:
            if idx == 3:
                out["hop"].append(fronts(g, c, 1.0, ctr, "mode=hop", "rfrac=0.1,0.2,0.3"))
                out["wave_4a"].append(fronts(g, c, 1.0, ctr, "mode=wave", f"sigma={4 * a}", "rec=4,6,8"))
            else:
                out["wave_4a"].append(fronts(g, c, 1.0, ctr, "mode=wave", f"sigma={4 * a}", "rec=4,6"))
        if idx == 3:
            out["wave_8a"].append(fronts(g, c, 1.0, PCENTRES[0], "mode=wave", f"sigma={8 * a}", "rec=4,6"))
        return out
    return f


def job_abl_random():
    n0 = 48024
    snaps, err = grow("poisson", "rand", "mode=random", "clock=reset", "snaps=0", f"nsnaps={8 * n0},{64 * n0}", f"lm={OUT}/poisson.lmpos", "seed=31", "check=1")
    return {"snaps": snaps, "stderr": err, "meas": [measure_pair("rand", i) for i in range(3)]}


def job_abl_pachner():
    """Plan A's main rule, Plan A's binary and start files, measured with this plan's settings (first 16 tetrads)."""
    p = f"{SNAP}/pach"
    r = sh([f"{PLAN_A}/part1/pachner", f"{PLAN_A}/out/start_tets.bin", f"{PLAN_A}/out/start_regions.bin", f"{PLAN_A}/out/start.lm", p,
            "mode=poisson", "relax=1", "nfinal=1280000", "seed=11"], cwd=f"{PLAN_A}/part1")
    gens = [json.loads(l) for l in r.stdout.strip().split("\n")]
    out = {"gen": gens, "meas": []}
    for j in (0, 3, 6):
        for ext in ("lm", "dlm"):
            ids = np.fromfile(f"{p}_{j}.{ext}", np.int32)[1:65]; write_ids(f"{p}_{j}.{ext}16", ids)
        out["meas"].append({"j": j, "vertex": measure(f"{p}_{j}.vg", f"{p}_{j}.lm16"), "dual": measure(f"{p}_{j}.dg", f"{p}_{j}.dlm16")})
    return out


def landmarks_np(X, tets, lmpos, box):
    from scipy.spatial import cKDTree
    v = cKDTree(X % box, boxsize=box * (1 + 1e-12)).query(lmpos % box)[1]
    order = np.argsort(tets.ravel(), kind="stable"); flat = tets.ravel()[order]
    t = order[np.searchsorted(flat, v)] // 4                   # one tetrahedron containing each landmark vertex
    return v, t


def read_lmpos(name):
    return np.fromfile(f"{OUT}/{name}.lmpos", np.float32, offset=4).reshape(-1, 3).astype(float)


def job_abl_rawdel():
    """Raw Delaunay start (no pre-subdivision), labels = global vertex order.  (a) the rule as stated, with closure;
    (b) every tetrahedron cutting its own refinement edge with no closure (the critique's chk1), pushed through the
    same measurements on the vertex graph (a dual graph does not exist: faces do not match)."""
    out = {}
    r = sh([f"{HERE}/grow", f"{OUT}/rawdel.start", f"{SNAP}/rawc", "snaps=0,1,2,3,4,5,6", f"lm={OUT}/rawdel.lmpos", "check=1"])
    out["with_closure"] = [json.loads(l) for l in r.stdout.strip().split("\n")]
    if len(out["with_closure"]) == 7 and "closure_failed" not in out["with_closure"][-1]:      # closure ended: measure both graphs
        out["with_closure_meas"] = {str(L): measure_pair("rawc", L) for L in (0, 3, 6)}
    X, tets, types, _, _, box = read_start(f"{OUT}/rawdel.start"); X = X.astype(float); tets = tets.astype(np.int64); nv = len(X)
    lmpos = read_lmpos("rawdel"); out["no_closure"] = []; mids = None
    for L in range(7):
        hang = 0
        if L:
            tets, types, nv, hang, X, mids = bisect_level(tets, types, nv, X, box, mids)
        row = {"level": L, "tets": int(len(tets)), "vertices": int(nv), "hanging_edges": hang}
        try:
            dual_graph_edges(tets); row["faces_pair_up"] = True
        except RuntimeError:
            row["faces_pair_up"] = False
        if L in (0, 3, 6) and row["faces_pair_up"]:            # conforming here: same mesh as with closure (cross-check)
            a, b = vertex_graph_edges(tets, nv); write_graph(f"{SNAP}/rawn_{L}.vg", nv, a, b)
            v, _ = landmarks_np(X, tets, lmpos, box); write_ids(f"{SNAP}/rawn_{L}.lm", v)
            row["vertex"] = measure(f"{SNAP}/rawn_{L}.vg", f"{SNAP}/rawn_{L}.lm")
        out["no_closure"].append(row)
    return out


def job_red_poisson():
    X, tets, _, _, _, box = read_start(f"{OUT}/poisson.start"); X = X.astype(float); tets = tets.astype(np.int64); nv = len(X)
    lmpos = read_lmpos("poisson"); rows = []
    for L in range(3):
        if L:
            tets, nv, X = red_level(tets, nv, X, box)
        a, b = vertex_graph_edges(tets, nv); write_graph(f"{SNAP}/redp_{L}.vg", nv, a, b)
        a, b = dual_graph_edges(tets); write_graph(f"{SNAP}/redp_{L}.dg", len(tets), a, b)        # raises unless conforming
        v, t = landmarks_np(X, tets, lmpos, box); write_ids(f"{SNAP}/redp_{L}.lm", v); write_ids(f"{SNAP}/redp_{L}.dlm", t)
        rows.append({"level": L, "tets": int(len(tets)), "vertices": int(nv), "conforming": True, **measure_pair("redp", L)})
    return {"rows": rows}


def job_red_kuhn():
    X, tets, _, _, _, box = read_start(f"{OUT}/kuhn3.start"); X = X.astype(float); tets = tets.astype(np.int64); nv = len(X)
    for L in range(5):
        tets, nv, X = red_level(tets, nv, X, box)
    a, b = vertex_graph_edges(tets, nv); write_graph(f"{SNAP}/redk.vg", nv, a, b); X.astype(np.float32).tofile(f"{SNAP}/redk.vx")
    a, b = dual_graph_edges(tets); write_graph(f"{SNAP}/redk.dg", len(tets), a, b); centroids(X, tets, box).astype(np.float32).tofile(f"{SNAP}/redk.tx")
    out = {"tets": int(len(tets)), "vertices": int(nv), "a": spacing(3.0, len(tets))}
    for which, ext in (("vg", "vx"), ("dg", "tx")):
        g, c = f"{SNAP}/redk.{which}", f"{SNAP}/redk.{ext}"
        out[which] = {"hop": fronts(g, c, 3.0, K3C[which], "mode=hop", "rfrac=0.15,0.3"),
                      "wave": fronts(g, c, 3.0, K3C[which], "mode=wave", f"sigma={4 * out['a']}", "rec=4,6,8")}
    return out


STAG = {   # name: (start, extra args, write graphs?)
    "sA": ("kuhn6_ph", ["offset=0", "P0=60", "r=1.1"], True),
    "sB": ("kuhn6_ph", ["offset=0.618", "P0=60", "r=1.1"], True),
    "sAconst": ("kuhn6_ph", ["offset=0", "P0=60", "r=1"], False),
    "sB2": ("kuhn6_ph", ["offset=0.1", "P0=60", "r=1.1"], False),
    "sC": ("kuhn6_ph", ["clock=reset", "P0=60", "r=1.1"], False),
}
STAG_SNAPS = [6, 6.5, 9, 9.5, 12, 12.5]


def job_stag(name):
    def f():
        start, args, graphs = STAG[name]
        snaps, err = grow(start, name, "snaps=" + ",".join(str(s) for s in STAG_SNAPS), f"lm={OUT}/kuhn6_ph.lmpos", f"series={OUT}/series_{name}.txt",
                          *(["coords=1"] if graphs else ["vg=0", "dg=0"]), *args)
        out = {"snaps_u": STAG_SNAPS, "snaps": snaps, "stderr": err, "args": args}
        if graphs:
            which = range(len(STAG_SNAPS)) if name == "sA" else [1, 3, 5]
            out["meas"] = {str(STAG_SNAPS[i]): measure_pair(name, i) for i in which}
            n = snaps[5]["tets"]; a = spacing(6.0, n); out["a_12.5"] = a
            out["wave_12.5"] = {w: fronts(f"{SNAP}/{name}_5.{w}", f"{SNAP}/{name}_5.{e}", 6.0, (3.01, 3.02, 3.03), "mode=wave", f"sigma={4 * a}", "rec=4,6,8") for w, e in (("dg", "tx"), ("vg", "vx"))}
            if name == "sA":           # the uniform mesh of the same run (generation boundary), same source, for reference
                a = spacing(6.0, snaps[4]["tets"]); out["a_12"] = a
                out["wave_12"] = {w: fronts(f"{SNAP}/{name}_4.{w}", f"{SNAP}/{name}_4.{e}", 6.0, (3.01, 3.02, 3.03), "mode=wave", f"sigma={4 * a}", "rec=4,6,8") for w, e in (("dg", "tx"), ("vg", "vx"))}
        return out
    return f


def job_stag_p(name, offset):
    def f():
        snaps, err = grow("poisson_ph", name, "snaps=5.5,6", f"lm={OUT}/poisson.lmpos", f"series={OUT}/series_{name}.txt", f"offset={offset}", "P0=60", "r=1.1")
        return {"snaps_u": [5.5, 6], "snaps": snaps, "stderr": err, "meas": {"5.5": measure_pair(name, 0)}}
    return f


def job_controls():
    L = 96; idx = np.arange(L ** 3).reshape(L, L, L)
    write_graph(f"{SNAP}/cubic.vg", L ** 3, np.concatenate([idx.ravel()] * 3), np.concatenate([np.roll(idx, -1, a).ravel() for a in range(3)]))
    np.stack(np.meshgrid(*[np.arange(L)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(np.float32).tofile(f"{SNAP}/cubic.vx")
    g, c = f"{SNAP}/cubic.vg", f"{SNAP}/cubic.vx"
    return {"hop": fronts(g, c, L, (48, 48, 48), "mode=hop", "rfrac=0.15,0.3"),
            "wave_sigma4": fronts(g, c, L, (48, 48, 48), "mode=wave", "sigma=4", "rec=4,6,8"),
            "wave_sigma2": fronts(g, c, L, (48, 48, 48), "mode=wave", "sigma=2", "rec=4,6,8,16"),
            "wave_point": fronts(g, c, L, (48, 48, 48), "mode=wave", "smooth=0", "unit=4", "rec=4,6,8")}


# name: (function, memory GB, dependencies)
K3N = {3: 162 * 2 ** 15, 4: 162 * 2 ** 16, 5: 162 * 2 ** 17, 6: 162 * 2 ** 18}
PN = {2: 48024 * 64, 3: 48024 * 512}
JOBLIST = {
    "grow_k3": (job_grow_k3, 4.0, []),
    "grow_p": (job_grow_p, 2.4, []),
    "abl_random": (job_abl_random, 1.2, []),
    "abl_pachner": (job_abl_pachner, 1.5, []),
    "abl_rawdel": (job_abl_rawdel, 1.5, []),
    "red_poisson": (job_red_poisson, 2.5, []),
    "red_kuhn": (job_red_kuhn, 3.0, []),
    "controls": (job_controls, 0.5, []),
    "t0_k3": (job_t0("kuhn3", 18), 4.0, []), "t0_p": (job_t0("poisson", 9), 2.4, []),
    **{f"stag_{n}": (job_stag(n), 1.5, []) for n in STAG},
    "stag_pA": (job_stag_p("pA", 0), 1.0, []), "stag_pB": (job_stag_p("pB", 0.618), 1.0, []),
    **{f"meas_k3_{i}": (job_meas_k3(i), 3.3 if i == 6 else 0.6, ["grow_k3"]) for i in (0, 1, 2, 3, 6)},
    **{f"meas_p_{i}": ((lambda i=i: measure_pair("p", i)), 2.0 if i == 3 else 0.4, ["grow_p"]) for i in range(4)},
    **{f"fronts_k3_{i}_{w}": (job_fronts_k3(i, K3N[i], w, 4), {3: 0.6, 4: 1.1, 5: 2.0, 6: 3.6}[i] * (1 if w == "dg" else 0.5), ["grow_k3"]) for i in (3, 4, 5, 6) for w in ("vg", "dg")},
    **{f"fronts_k3_6_{w}_s{s}": (job_fronts_k3(6, K3N[6], w, s), 3.6 if w == "dg" else 1.8, ["grow_k3"]) for w in ("vg", "dg") for s in (2, 8)},
    **{f"fronts_p_{i}_{w}": (job_fronts_p(i, PN[i], w), (2.2 if i == 3 else 0.4) * (1 if w == "dg" else 0.5), ["grow_p"]) for i in (2, 3) for w in ("vg", "dg")},
}

lock = threading.Lock(); state = {"mem": 0.0, "running": set(), "failed": {}}


def done(name):
    return os.path.exists(f"{JOBS}/{name}.json")


def worker(todo):
    while True:
        with lock:
            pick = None
            for name in todo:
                fn, mem, deps = JOBLIST[name]
                if name in state["running"] or done(name) or name in state["failed"]:
                    continue
                if any(d in state["failed"] for d in deps):
                    state["failed"][name] = "dependency failed"; continue
                if all(done(d) for d in deps) and state["mem"] + mem <= MEM_BUDGET:
                    pick = name; state["running"].add(name); state["mem"] += mem; break
            left = [n for n in todo if not done(n) and n not in state["failed"]]
            if pick is None and not left:
                return
        if pick is None:
            time.sleep(0.5); continue
        t0 = time.time()
        try:
            res = JOBLIST[pick][0]()
            json.dump(res, open(f"{JOBS}/{pick}.json.tmp", "w")); os.replace(f"{JOBS}/{pick}.json.tmp", f"{JOBS}/{pick}.json")
            msg = f"{pick} {time.time() - t0:.1f}"
        except Exception as e:                                   # keep going with the other jobs; the failure is recorded
            with lock:
                state["failed"][pick] = str(e)[-1500:]
            msg = f"{pick} FAILED after {time.time() - t0:.1f}: {str(e)[-300:]}"
        with lock:
            state["running"].discard(pick); state["mem"] -= JOBLIST[pick][1]
            open(f"{OUT}/timing.log", "a").write(msg + "\n")
        print(msg, flush=True)


if __name__ == "__main__":
    todo = sys.argv[1:] or list(JOBLIST)
    t0 = time.time()
    th = [threading.Thread(target=worker, args=(todo,)) for _ in range(2)]
    [t.start() for t in th]; [t.join() for t in th]
    print(f"wall {time.time() - t0:.0f}s; failed: {json.dumps(state['failed'])}")
