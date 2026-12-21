"""Puts sim_quantum and sim_burns (read-only dependencies) and this folder on sys.path.  The sim_edge root is NOT
added: its thresholds.py would shadow sim_quantum's; run_photon_tests.py loads it by path instead."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(os.path.dirname(ROOT), 'sim_quantum'), os.path.join(os.path.dirname(ROOT), 'sim_burns'), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
