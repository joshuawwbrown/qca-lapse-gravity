"""Puts the read-only upstream engines (sim_quantum, sim_burns, sim_edge/item4) and this folder on sys.path.
The sim_edge4 root is NOT added (its thresholds.py would shadow sim_quantum's); load_thresholds() reads it by path."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.path.dirname(ROOT)
for p in (os.path.join(BASE, 'sim_quantum'), os.path.join(BASE, 'sim_burns'), os.path.join(BASE, 'sim_edge', 'item4'), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)


def load_thresholds():
    spec = importlib.util.spec_from_file_location('edge4_thresholds', os.path.join(ROOT, 'thresholds.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
