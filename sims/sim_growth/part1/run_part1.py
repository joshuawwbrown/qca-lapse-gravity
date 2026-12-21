"""Part 1 driver: grows every rule and control, measures every snapshot, writes out/part1/<run>.jsonl.

Usage: python3 run_part1.py [run names ...]     (no names = all runs; finished runs are skipped)
Two runs execute at a time (the machine has 2 cores).  Snapshot graphs are deleted after measurement.
"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")
RES = os.path.join(OUT, "part1")
TMP = os.path.join(OUT, "snap")
NFINAL = 1280000
SPECTRAL_AT = (0, 3)             # start and middle (8 N0); the last snapshot of a run is always included
MEASURE_SEED = 7

PACH = ["./pachner", f"{OUT}/start_tets.bin", f"{OUT}/start_regions.bin", f"{OUT}/start.lm"]
GSPL = ["./gsplit", f"{OUT}/start_knn.vg", f"{OUT}/start_regions.bin", f"{OUT}/start.lm"]

# run name -> (kind, generator command (prefix appended as needed), description)
RUNS = {
    # main rule and its variants: Pachner moves on a triangulation, coordinate-free
    "pach_main":   ("pachner", PACH + ["{p}", "mode=poisson", "relax=1", f"nfinal={NFINAL}", "seed=11"], "Pachner: random births + valence flips"),
    "pach_gen":    ("pachner", PACH + ["{p}", "mode=gen", "relax=1", f"nfinal={NFINAL}", "seed=11"], "Pachner: every cell splits once per generation + flips"),
    "pach_noflip": ("pachner", PACH + ["{p}", "mode=poisson", "relax=0", f"nfinal={NFINAL}", "seed=11"], "Pachner: births only, no flips"),
    "pach_bd":     ("pachner", PACH + ["{p}", "mode=poisson", "relax=1", "death=0.6667", "nfinal=320000", "seed=11"], "Pachner: births and deaths 3:2 + flips (to 16 N0)"),
    # variant picked from explore_variants.py (largest hop growth at 8 N0): the new cell is put ON a link, which cuts it;
    # flips pull edge valence to 5 and cell degree to 12
    "pach_bisect_deg": ("pachner", PACH + ["{p}", "mode=poisson", "birth=bisect", "relax=1", "alpha=4.0", "n0=12", f"nfinal={NFINAL}", "seed=11"], "Pachner variant: birth cuts a link + valence and degree flips"),
    # secondary rule: coordinate-free edge split on a plain graph
    "g2":          ("graph", GSPL + ["{p}", "mode=poisson", "cap=0", f"nfinal={NFINAL}", "seed=12"], "edge split (G2)"),
    "g2_gen":      ("graph", GSPL + ["{p}", "mode=gen", "cap=0", f"nfinal={NFINAL}", "seed=12"], "edge split, once per generation"),
    "g2e":         ("graph", GSPL + ["{p}", "mode=poisson", "cap=14", f"nfinal={NFINAL}", "seed=12"], "edge split + degree cap 14 (G2e)"),
    # control (a): kNN scaffold
    "knn":         ("graph", ["python3", "knn_scaffold.py", OUT, "{p}", "mode=poisson", f"nfinal={NFINAL}", "seed=13"], "control (a): kNN scaffold, random births"),
    "knn_gen":     ("graph", ["python3", "knn_scaffold.py", OUT, "{p}", "mode=gen", f"nfinal={NFINAL}", "seed=13"], "control (a): kNN scaffold, once per generation"),
    "knn_bd":      ("graph", ["python3", "knn_scaffold.py", OUT, "{p}", "mode=bd", f"nfinal={NFINAL}", "seed=13"], "control (a): kNN scaffold, births and deaths 3:2"),
    # controls (b) and (c): static graphs, no growth
    "static_delaunay": ("static", [("delaunay", 20000), ("delaunay", 160000), ("delaunay", 1280000)], "controls (b,c): static Poisson-Delaunay graphs"),
    "static_knn":      ("static", [("knn", 20000), ("knn", 160000), ("knn", 1280000)], "controls (b,c): static Poisson kNN graphs"),
}


def measure(graph, lm, spectral, balls=48, edges=20000):
    cmd = ["./measure", graph, lm, f"seed={MEASURE_SEED}", f"balls={balls}", f"edges={edges}", f"spectral={int(spectral)}", "smax=32"]
    return json.loads(subprocess.run(cmd, cwd=HERE, check=True, capture_output=True, text=True).stdout)


def run(name):
    kind, cmd, desc = RUNS[name]
    dst = os.path.join(RES, name + ".jsonl")
    if os.path.exists(dst):
        return f"{name}: already done"
    t0 = time.time()
    rows = []
    if kind == "static":
        for j, (fam, n) in zip((0, 3, 6), cmd):
            if n == 20000:
                g, lm = f"{OUT}/start_{fam}.vg", f"{OUT}/start.lm"
            else:
                g, lm = f"{OUT}/fresh_{fam}_{n}.vg", f"{OUT}/fresh_{fam}_{n}.lm"
                if not os.path.exists(g):
                    subprocess.run(["python3", "fresh.py", OUT, str(n), fam], cwd=HERE, check=True, capture_output=True)
            rows.append({"run": name, "desc": desc, "j": j, "gen": {"j": j, "N": n}, "meas": measure(g, lm, True)})
    else:
        p = os.path.join(TMP, name)
        gen = subprocess.run([c.replace("{p}", p) for c in cmd], cwd=HERE, check=True, capture_output=True, text=True)
        with open(os.path.join(RES, name + ".gen.log"), "w") as f:
            f.write(gen.stderr)
        gens = [json.loads(line) for line in gen.stdout.strip().split("\n")]
        for g in gens:
            j = g["j"]
            full = j in SPECTRAL_AT or j == gens[-1]["j"]
            row = {"run": name, "desc": desc, "j": j, "gen": g, "meas": measure(f"{p}_{j}.vg", f"{p}_{j}.lm", full)}
            if kind == "pachner" and full:                   # dual graph (tetrahedra as cells): hop distances and ball growth only
                row["dual"] = measure(f"{p}_{j}.dg", f"{p}_{j}.dlm", False, balls=16, edges=0)
            rows.append(row)
            for ext in ("vg", "dg"):
                if os.path.exists(f"{p}_{j}.{ext}"):
                    os.remove(f"{p}_{j}.{ext}")
    with open(dst, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return f"{name}: done in {time.time() - t0:.0f}s"


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True); os.makedirs(TMP, exist_ok=True)
    names = sys.argv[1:] or list(RUNS)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=2) as ex:
        for msg in ex.map(run, names):
            print(msg, flush=True)
    print(f"total wall time {time.time() - t0:.0f}s")
