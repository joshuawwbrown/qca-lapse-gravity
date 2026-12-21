"""Pre-registered expectations and pass/fail thresholds for the C1 noise-radiation test (plan H, version 2).

Written 2026-12-13 BEFORE c1_box.py produced any output (see results/thresholds_written.txt).
Do not tune these to results.  Anything decided after seeing output is marked POST-HOC where it is used.

Model at linear order (G = c = 1 in the box, cell = 1):
    ten fields hb^{mu nu}, each   d_t^2 hb - lap hb = 16 pi T^{mu nu}      (checks4/p3_lattice.c wave rule)
Reviewer's estimate (review_final/check_noise_radiation.py), per unit volume:
    du/dt = 2 pi G c^2 S n_k,   n_k = Int d^3k/(2 pi)^3 exp(-k^2 R0^2) = 1 / (8 pi^1.5 R0^3)
    S = two-sided spectral density of the record noise,  S = m0^2 / (4 (4 pi)^1.5 R0^3 lambda)   (regime G)
In the box n_k is the mode sum (1/N^3) Sum_{k != 0} exp(-k^2 R0^2) x (kernel of any time-averaging).

Energy densities (volume averages), two conventions, both reported:
    positive sum:  (1/64 pi) [ 1/2 |d hb00|^2 + 2 Sum_i |d hb0i|^2 + Sum_ij |d hbij|^2 ]
    GR-like:       (1/64 pi) [ d hb_mn d hb^mn - 1/2 (d hb)^2 ]   (link tallies enter with a minus sign)
    with |d X|^2 = |d_t X|^2 + |grad X|^2.  For hb00 alone both equal the reviewer's (1/8 pi G)[(Phi_t/c)^2 + |grad Phi|^2].
"""
import math

# ---- run parameters (fixed here)
N_MAIN, DT, R0_MAIN, T_RUN = 64, 0.25, 1.5, 200.0
SEEDS_MAIN = (20261301, 20261302, 20261303)
S_UNIT = 1.0                       # record noise density in box units (results are linear in S)

# ---- source (i): T00 only (the regime-G record as written in sim_burns/window.py)
T00_RATE_RATIO = (1.00, 0.03)      # measured du/dt / (2 pi S n_k,box): expected 1.00 +- 0.03
T00_TENSOR_SHARE_MAX = 1e-10       # transverse-traceless energy / hb00 energy
T00_CONSTRAINT_EXPONENT = (0.5, 0.1)   # rms |d_mu hb^{mu 0}| grows as t^0.5 (+- 0.1)

# ---- source (ii): conserved, white M_ij:  T00 = d_i d_j M_ij, T0i = -d_j dM_ij/dt, Tij = d2M_ij/dt2
# M_ij isotropic Gaussian: <M_ij M_kl> = S_M (d_ik d_jl + d_il d_jk)/2 per unit volume and time.
# analytic expectation (mine, before running): TT rate / hb00 rate = 4; plan's threshold: within 10x.
WHITE_M_TT_OVER_SCALAR = (0.1, 10.0)
WHITE_M_TT_OVER_SCALAR_ANALYTIC = 4.0
CONSERVED_CONSTRAINT_MAX = 1e-13   # rms constraint / rms |d_t hb|, sources (ii) and (iii)

# ---- source (iii): conserved breathing, M_ij = delta_ij m
BREATHING_TENSOR_MAX = 1e-10       # TT energy rate / hb00 energy rate of the SAME run, and / source (i) rate
BREATHING_GR_ENERGY_MAX = 0.02     # |GR-like energy rate| / positive-sum rate; exact 0 in the continuum, the
#                                    remainder is time-step error and must fall as dt^2 (ratio 4 +- 1.5 for dt halved)
BREATHING_POSITIVE_OVER_00 = (11.0, 0.5)   # analytic: positive-sum rate = (1/2 + 2 + 3)/(1/2) = 11 x hb00 rate

# ---- source (iv): time-averaged record (boxcar over tau)
TAVG_RATE_VS_NK = (1.00, 0.06)     # measured rate / (2 pi S n_k(tau)), n_k(tau) = mode sum with the boxcar kernel
TAUS = (2.0, 4.0, 8.0)

# ---- scalings (source i)
SCALING_TOL = 0.05                 # rate / (2 pi S n_k) within 5% of 1 for every (S, R0, box size) tried
MATTER_INDEPENDENCE_TOL = 0.04     # Poisson record: rate(with matter s1 n = 0.01 b) / rate(empty) = 1.01 +- 0.04
POISSON_VS_GAUSS_TOL = 0.05        # Poisson click record with b dt = 0.05 gives the same rate at equal S

# ---- extrapolation: critic's numbers to be checked (not thresholds)
CRITIC = dict(R0=4.2e-5, lam=1.8e-26, u_over_crit=7.5e28, omega_25Hz=2e-3, ligo_recalled=1e-9,
              need_R03lam=1e-32, need_tau=0.1)
REVIEWER = dict(best=7.5e16, worst=4e44)       # u / critical after 13.8 Gyr over the window
# detector-band criterion: Omega_gw(25 Hz) below the published O3 isotropic limit (value looked up in c1_inputs.py);
# total-energy criterion: u(13.8 Gyr) / critical < 1e-6 if the wave energy gravitates (order of the N_eff-type limit on
# extra radiation, recalled; any threshold up to 1 gives the same verdict if the ratios are > 1e10).
TOTAL_ENERGY_MAX_OVER_CRIT = 1e-6

# ---- no-signalling recheck for the surviving repair (exact, small lattice)
NOSIG_EXACT = 1e-9                 # same number as sim_burns/burn_thresholds.py NOSIG_TV_EXACT
NOSIG_ABLATION_FAIL = 0.05         # the ablation (potential-type record readable by Bob) must differ by at least this
