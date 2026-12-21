"""sys.path for item 5: sim_quantum and sim_edge2/itemE (read-only upstream) and this folder; thresholds by path."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.path.dirname(ROOT)
for p in (os.path.join(BASE, 'sim_quantum'), os.path.join(BASE, 'sim_edge2', 'itemE'), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)


def load_thresholds():
    spec = importlib.util.spec_from_file_location('edge4_thresholds', os.path.join(ROOT, 'thresholds.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
