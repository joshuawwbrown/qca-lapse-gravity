"""Measured inputs used by c1_extrapolate.py.  status: 'looked up' = fetched this round; 'recalled' = from memory."""
import os
INPUTS = [
    ('LVK_O3_FLAT', 5.8e-9, 'Omega_gw <= 5.8e-9 (95%), flat spectrum, 99% of sensitivity in 20-76.6 Hz; LIGO-Virgo-KAGRA O3 '
     'isotropic search, Abbott et al., Phys. Rev. D 104, 022004 (2021)', 'looked up', 'https://arxiv.org/abs/2101.12130'),
    ('LVK_O3_A23', 3.4e-9, 'same paper: Omega_gw(25 Hz) <= 3.4e-9 for spectral index 2/3 (20-90.6 Hz)', 'looked up',
     'https://arxiv.org/abs/2101.12130'),
    ('LVK_O3_A3', 3.9e-10, 'same paper: Omega_gw(25 Hz) <= 3.9e-10 for spectral index 3 (20-291.6 Hz); the f^3 case is '
     'the one that matches a white source', 'looked up', 'https://arxiv.org/abs/2101.12130'),
    ('NG15_A', 2.4e-15, 'NANOGrav 15 yr: characteristic strain 2.4 (+0.7 -0.6) e-15 at 1/yr for an f^(-2/3) spectrum '
     '(median, 90% interval); Agazie et al., ApJL 951, L8 (2023)', 'looked up', 'https://arxiv.org/abs/2306.16213'),
    ('H0', 67.4, 'km/s/Mpc, Planck 2018 (as quoted in arXiv:2409.17846 next to the Omega_gw - h_c relation)', 'looked up',
     'https://arxiv.org/pdf/2409.17846'),
    ('T_AGE', 4.35e17, 's, 13.8 Gyr', 'recalled', ''),
    ('U_CMB', 4.2e-14, 'J/m^3, CMB energy density', 'recalled', ''),
    ('GW_F_SEEN', 300.0, 'Hz: compact-binary signals are observed with the expected amplitude (to ~10%) up to at least '
     'a few hundred Hz', 'recalled', ''),
    ('PSR_PDOT_FRAC', 2e-3, 'Hulse-Taylor pulsar: orbital decay agrees with the quadrupole formula to ~0.2%', 'recalled', ''),
    ('PSR_PB', 27907.0, 's, Hulse-Taylor orbital period', 'recalled', ''),
    ('PSR_PBDOT', 2.4e-12, 's/s, magnitude of its orbital period derivative', 'recalled', ''),
    ('LPF_R', 0.0285, 'm, radius of the equal-volume sphere used for the LISA Pathfinder test mass (sim_edge3 audit)',
     'copied', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_edge3/results/audit.txt')),
    ('LPF_EDGE', 1.606e-44, 'm^3/s, lower edge R0^3 lambda of the regime-G window from LISA Pathfinder', 'copied',
     os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_edge3/results/audit.txt')),
    ('BMV_NOISE_X_LAM', 8.7783e-27, '1/s^2: gravity-noise dephasing rate x lambda, 1e-14 kg, 250 um, R0 = 4.217e-5 m',
     'copied', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_edge3/results/audit.txt')),
    ('BMV_BACK_OVER_LAM', 3.6258e25, 'back-action rate / lambda for the same mass', 'copied',
     os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_edge3/results/audit.txt')),
]
V = {k: v for (k, v, *_r) in INPUTS}
