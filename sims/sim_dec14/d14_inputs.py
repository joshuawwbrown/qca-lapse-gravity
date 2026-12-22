"""Measured or stored numbers used in this round.  status: 'looked up' = fetched this round; 'recalled' = from
memory, not checked this round; 'copied' = taken from a stored result file of an earlier round (path given)."""
import os
INPUTS = [
    ('LPF_S', 9.635e-13, 'kg^2 s/m^3: largest record noise LISA Pathfinder allows', 'copied', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_edge3/results/audit.txt')),
    ('LPF_EDGE', 1.606e-44, 'm^3/s: lower edge R0^3 lambda of the regime-G window', 'copied', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_edge3/results/audit.txt')),
    ('T_AGE', 4.35e17, 's, 13.8 Gyr', 'recalled', ''),
    ('RHO_CRIT_J', 7.670e-10, 'J/m^3, critical density for H0 = 67.4 km/s/Mpc', 'copied', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_c1/results/extrapolate.txt')),
    ('EHT_VLTI', (-0.08, 0.09, 0.09), 'Sgr A* shadow size against Schwarzschild: value, minus, plus (EHT 2022, VLTI mass prior)', 'copied',
     os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_edge2/thresholds.py (C_EHT)')),
    ('EHT_KECK', (-0.04, 0.10, 0.09), 'same, Keck mass prior', 'copied', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_edge2/thresholds.py (C_EHT)')),
    ('O3_ECHO', None, 'Uchikata et al. 2023: template search for echoes after O3 binary-black-hole events, two echo models; p-values consistent with '
     'noise, no significant echoes.  The abstract gives no amplitude limit and no delay range.', 'looked up', 'https://arxiv.org/abs/2309.01894'),
    ('GW150914', (36.0, 29.0, 62.0), 'solar masses: two holes and the remnant; about 3 radiated (Abbott et al., PRL 116, 061102 (2016))', 'recalled', ''),
    ('A_S', 2.1e-9, 'primordial scalar amplitude (Planck 2018 VI, arXiv:1807.06209)', 'recalled', ''),
    ('MODEL_QNM_A', complex(0.46422, -0.09212), 'l = 2 mode of the model, operator A, exponential reading', 'copied', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_edge2/results/itemC.txt')),
]
V = {k: v for (k, v, *_r) in INPUTS}
# regime-G window rows: R0 [m], lower lambda, upper lambda [1/s]; copied from ../sim_c1/results/extrapolate.txt section 1
WINDOW_ROWS = [(1.0e-8, 1.8e-20, 1.3e-18), (1.0e-7, 1.8e-23, 1.3e-16), (1.0e-6, 1.8e-26, 1.3e-14), (1.0e-5, 1.8e-29, 3.2e-13), (4.2e-5, 2.4e-31, 1.8e-14)]
