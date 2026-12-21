"""Puts ../sim_quantum on sys.path (the burn code imports the quantum-board engine, never the
other way round).  Module names here are prefixed burn_ so nothing shadows sim_quantum's
thresholds.py / setups.py / harness.py / plots.py."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_QUANTUM = os.path.join(os.path.dirname(HERE), 'sim_quantum')
if SIM_QUANTUM not in sys.path:
    sys.path.insert(0, SIM_QUANTUM)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
