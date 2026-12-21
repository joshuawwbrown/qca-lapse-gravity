"""Audit of sim_edge2 item D: inputs, experiment table and expectations written BEFORE any sim_edge3 code was run
(time stamp and md5 in results/prereg_written.txt).

status: 'looked up' = fetched this round (link); 'via' = taken from a secondary source fetched this round;
'recalled' = from memory, not checked; 'assumed' = a placeholder I chose, not a measured value.
"""
import math

G, HBAR, M0, C = 6.674e-11, 1.0546e-34, 1.6605e-27, 2.998e8
FOURPI32 = (4*math.pi)**1.5
SEED = 20261213

# shape: 'hold' = separation dx for the whole time tau; 'tri' = separation opens linearly to dx at tau/2 and closes
# crit: the largest exponent Gamma*tau compatible with what was seen (ln(1/C) for a reported contrast C; 1 where
#       only "fringes were seen" is used, as in Plan D; for a phase-resolved run: sigma_phi^2 / 2)
EXPERIMENTS = [
    dict(key='KDTL', name='25 kDa molecules (Fein 2019)', m=25000*M0, dx=266e-9, tau=7e-3, shape='hold', R=2.75e-9, crit=1.0,
         status='looked up: mass > 25 kDa, delocalisation > 266 nm, coherence time 7-10 ms, diameter 5-6 nm',
         src='https://arndt.univie.ac.at/research/quantum-foundations/matter-wave-mass-record/ ; https://ui.adsabs.harvard.edu/abs/2019NatPh..15.1242F'),
    dict(key='NaCluster', name='170 kDa sodium clusters (Pedalino 2026)', m=170000*M0, dx=133e-9, tau=1e-2, shape='hold', R=4e-9, crit=1.0,
         status='looked up: > 170,000 Da, 133 nm, ~8 nm wide; tau = 10 ms is ASSUMED (flight time not looked up)',
         src='https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12823444/ ; https://scientificamerican.com/article/quantum-physicists-just-supersized-schroedingers-cat/'),
    dict(key='Kovachy', name='Rb-87 fountain, 54 cm (Kovachy 2015)', m=87*M0, dx=0.54, tau=2.08, shape='tri', R=0.0, crit=-math.log(0.28),
         status='looked up: up to 54 cm, timescale 1 s (abstract); via arXiv:2611.38148 App. H: recombined after 2.08 s, contrast 0.28',
         src='https://www.doi.org/10.1038/NATURE16155 ; https://arxiv.org/pdf/2611.38148'),
    dict(key='Panda', name='Cs-133 lattice hold, 70 s (Panda 2024)', m=133*M0, dx=1.9e-6, tau=70.0, shape='hold', R=0.0, crit=-math.log(0.03),
         status='looked up: coherence for 70 s; via arXiv:2611.38148 App. H: separation 1.9 um, contrast 0.03 at 70 s',
         src='https://arxiv.org/abs/2210.07289v3 ; https://arxiv.org/pdf/2611.38148'),
    dict(key='Overstreet', name='Rb-87 gravitational Aharonov-Bohm, 25 cm (Overstreet 2022)', m=87*M0, dx=0.25, tau=2.0, shape='tri', R=0.0,
         crit=0.13**2/2,
         status='looked up: wave packet separation 25 cm, 52 hbar k, 1.25 kg tungsten, closest approach 7 cm; duration 2T = 2 s is '
                'ASSUMED (not found); criterion = phase scatter 130 mrad per shot, looked up for the related 2017 Stanford gradiometer',
         src='https://arxiv.org/pdf/2209.02214v2 ; https://arxiv.org/pdf/1610.03832'),
    dict(key='Neutron', name='perfect-crystal neutron interferometer', m=1.00866*M0, dx=0.05, tau=1e-4, shape='hold', R=0.0, crit=1.0,
         status='looked up: path separation "several centimetres" (5 cm is my reading), transit about 100 us at 2000 m/s',
         src='https://pmc.ncbi.nlm.nih.gov/articles/PMC8751735 ; https://library.oapen.org/bitstream/20.500.12657/59109/1/9780198712510_Print.pdf'),
    dict(key='Cat16ug', name='16 ug acoustic cat state (Bild 2023)', m=16.2e-9, dx=2.1e-18, tau=1e-5, shape='hold', R=6.2e-5, crit=1.0,
         status='looked up: effective mass 16.2 ug, delocalisation 2.1e-18 m, mode volume ~0.001 mm^3 (equal-volume sphere 62 um), '
                'negativity gone within ~10 us.  Treated as a RIGID sphere of the full effective mass: a generous over-estimate (the mode '
                'is a standing wave of ~500 half-waves whose displacements alternate in sign)',
         src='https://arxiv.org/pdf/2211.00449'),
]
# proposals (not done): what a positive result would do
PROPOSALS = [
    dict(key='BMV', name='gravity-entanglement mass 1e-14 kg (Bose 2017, proposal)', m=1e-14, dx=250e-6, tau=2.5, shape='hold',
         R=(3*1e-14/(4*math.pi*3500.0))**(1/3.0), crit=1.0, status='looked up in sim_edge2 (thresholds.py D_BOSE)', src='https://arxiv.org/pdf/1707.06050.pdf'),
    dict(key='MAQRO', name='MAQRO-class 1e10 amu, 100 nm, 100 s (proposal)', m=1e10*M0, dx=1e-7, tau=100.0, shape='hold', R=1.2e-7, crit=1.0,
         status='recalled (mass, time as in sim_burns/window.py; 100 nm separation and radius recalled)', src=''),
]

# gravity-noise ceiling, as in sim_burns/window.py (LISA Pathfinder; values looked up there)
LPF = dict(ASD=1.74e-15, M=1.928, RHO=19881.0, src='https://www.doi.org/10.1103/PHYSREVLETT.120.061101 ; https://arxiv.org/pdf/1606.03637v2')

# ---------------------------------------------------------------------------------------------------------------
# EXPECTATIONS (paper estimates before running)
# ---------------------------------------------------------------------------------------------------------------
# Formula (point mass, separation dx, blur R0, white record noise S_rho = m0^2 / (4 (4 pi)^1.5 R0^3 lambda)):
#   Gamma_noise = m^2 G^2 S_rho J / (2 hbar^2),   J = Int d3y (phi(y - x1) - phi(y - x2))^2 -> 4 pi dx for dx >> R0
#               = G^2 m0^2 m^2 dx h(dx/2R0) / (16 sqrt(pi) hbar^2 R0^3 lambda)
#   h(z) = (1 + 1/(2 z^2)) erf(z) + exp(-z^2)/(sqrt(pi) z) - 2/(sqrt(pi) z)  -> 1 (z >> 1),  -> 2 z / (3 sqrt(pi)) (z << 1)
# LISA Pathfinder already caps the same S_rho (the window's lower edge): S_rho <= sig2_tm 5 R / (8 pi G^2) ~ 9.6e-13
# kg^2 s / m^3, so anywhere in the window  Gamma_noise <= ~2.4e36 [1/(kg^2 m s)] * m^2 * dx.
EXPECT_SRHO_MAX = 9.6e-13
EXPECT_COEFF = 2.4e36
#   -> largest exponent of any experiment done so far: Kovachy, ~3e-14 (13.5 decades short of 1).
EXPECT_WORST_DONE = ('Kovachy', 3e-14)
EXPECT_TOL_FACTOR = 2.0          # paper estimates must hold within this factor
#   -> the regime-G window keeps its full area (40.3 square decades on the sim_edge grid): NOT closed by this channel.
EXPECT_AREA_LEFT = 40.3
EXPECT_AREA_REMOVED_MAX = 0.05
# Reproduction of sim_edge2 item D by the new code path: noise x lambda = 8.778e-27 /s^2 at R0 = 4.217e-5 m, smallest
# loss in the window 0.9419.
EXPECT_D_NOISE_LAM, EXPECT_D_LOSS = 8.778327873268787e-27, 0.9419242897869358
REPRO_TOL = 2e-3
# Independent normalisation check: mode-by-mode minimum of (back-action + noise) must equal the published
# decoherence-diffusion floor  G m^2 / (sqrt(pi) hbar R0) (dx >> R0)  and  G m^2 dx^2 / (12 sqrt(pi) hbar R0^3) (dx << R0)
# (arXiv:2611.38148, looked up).  Expected ratio 1 within 1e-3.
FLOOR_TOL = 1e-3
# Real-space quadrature and lattice sum against the closed form J: within 1% (lattice slope within 2%).
J_TOL, LATTICE_TOL = 0.01, 0.02
# Lattice record simulation (Bernoulli burns per cell and tick; exact characteristic function and Monte Carlo):
# visibility against exp(-(back-action + noise exponent)) within 3 sigma of the Monte Carlo error; exact vs Gaussian
# formula within 2%.
MC_SIGMA = 3.0
