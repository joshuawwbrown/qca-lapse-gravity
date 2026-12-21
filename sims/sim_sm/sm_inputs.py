"""Measured and stored numbers used in this round, each marked: looked up (with URL, checked 2026-12-15 through a
stored copy of the page), recalled (from memory, not checked), or stored (copied from an earlier log in ..)."""
import math

# constants [recalled, CODATA 2018]
H = 6.62607015e-34          # J s
HBAR = H/(2*math.pi)
C = 2.99792458e8            # m/s
AMU = 1.66053907e-27        # kg
T_PL = 5.391247e-44         # s
L_PL = 1.616255e-35         # m
E_PL_EV = 1.220890e28       # eV
HC_EV_M = 1.23984198e-6     # eV m
HBARC_GEV_M = 1.97327e-16   # GeV m

# JILA mm-scale redshift: Bothwell et al., "Resolving the gravitational redshift within a millimeter atomic sample"
#   https://arxiv.org/abs/2109.12238v1   [looked up: abstract gives fractional frequency uncertainty 7.6e-21 and a
#   gradient "consistent with the gravitational redshift"]
JILA_UNCERTAINTY = 7.6e-21
#   [recalled from the paper body, NOT re-checked today: gradient -9.8(2.3)e-20 /mm, instability 4.4e-18/sqrt(tau/s),
#    ~92 h of data, ~1e5 atoms in the sample (5e4 per half)]
JILA_GRADIENT_PER_MM = (-9.8e-20, 2.3e-20)
JILA_INSTABILITY = 4.4e-18
JILA_HOURS = 92.0
JILA_ATOMS_PER_REGION = 5e4

# Chou, Hume, Rosenband, Wineland, "Optical Clocks and Relativity", Science 329, 1630 (2010)
#   https://tf.nist.gov/general/pdf/2447.pdf   [looked up: time dilation seen at relative speeds below 10 m/s; 33 cm
#   height change gave (4.1 +- 1.6)e-17; the paper claims agreement with the relativistic formula, not smoothness]
CHOU_SPEED = 10.0           # m/s
CHOU_HEIGHT_SHIFT = (4.1e-17, 1.6e-17)

# LHAASO Collaboration, "Stringent Tests of Lorentz Invariance Violation from LHAASO Observations of GRB 221009A"
#   https://arxiv.org/abs/2402.06009v3   [looked up: abstract gives E_QG,1 > 10 E_Pl and E_QG,2 > 6e-8 E_Pl, 95% CL]
LHAASO_EQG1_EPL = 10.0
LHAASO_EQG2_EPL = 6e-8
#   [stored, sim_edge2/thresholds.py, looked up there: E_QG,2 > 6.9e11 GeV subluminal; v = c (1 - 1.5 (E/E_QG,2)^2)]
LHAASO_EQG2_GEV = 6.9e11
LHAASO_EMAX_EV = 1.3e13     # highest photon energy, ~13 TeV [recalled]
#   [stored, sim_edge2/results/itemB.txt: quadratic dispersion coefficient beta of the vertex graph, largest value]
BETA_VERTEX_MAX = 0.1290

# caesium 70 s hold: Panda et al. 2024 [recalled; stored criterion sim_edge4/results/item8.txt: dephasing exponent <= 5]
CS_HOLD_S, CS_EXPONENT_MAX, CS_MASS_AMU = 70.0, 5.0, 132.905
EARTH_SURFACE_EPS = 6.96e-10   # GM/Rc^2 [stored]

# stored results quoted, not rerun
STORED = {
    'alpha1_scalar': -8, 'mercury_extra_arcsec_century': 992.7, 'frame_drag_scalar_ratio': -0.0000, 'frame_drag_vector_ratio': 1.0036,  # checks4/out_p1a.txt, out_p1b.txt
    'whole_tick_unitary_visibility': 0.1247, 'merged_timer_norm2': 7.363,                                                                # sim_edge4/results/item8.txt
    'mirror_share_ruleA': 1.000000000,                                                                                                    # sim_dec14/results/t3.txt 3e
}
