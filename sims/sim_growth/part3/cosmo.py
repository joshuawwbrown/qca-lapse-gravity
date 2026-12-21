"""Part 3: cosmology of cell creation as ODEs.  Writes out/part3.json and plots/part3_*.png.

Sections
  A. bound pair while cells are inserted, with (s = 1) and without (s = 0) dilution of the stored velocity
     (round-4 ODE:  dr/dt = Hc r + u,  du/dt = -GM/r^2 - s Hc u).
  B. speed of matter through the cells.
     T1: only the dark-energy part of expansion is creation and gravity pulls the matter back through the cells.
         Observations fix only Q = dHc/dt + Hc^2 (Riccati family).  Scan the whole family.
     T2: all expansion is creation: birth rate per cell b(t) = 3 H(t); comoving matter sits in its cells (u = 0).
         Also: what goes wrong if the background pull is kept as well (double counting).
  C. light at one hop per tick on a growing line of cells: Monte Carlo of arrival time and of the stretching of a
     pulse pair, against dn/dt = H n - 1 and 1 + z = a0/a.
  D. distance versus redshift against DESI DR2 BAO (arXiv:2503.14738, Table IV) for several birth-rate histories.
  E. birth-rate history and per-cell birth interval, today and over time.
All data values below were read from the DESI DR2 paper (Tables IV and V); nothing else is fitted to.
"""
import json, os, sys
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import minimize, brentq
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import plotstyle
from plotstyle import plt, SERIES, INK2
OUT = os.path.join(HERE, "..", "out"); PLOTS = os.path.join(HERE, "..", "plots")
GYR_PER_INV_H100 = 9.7779          # 1/(100 km/s/Mpc) in Gyr
C_KMS = 299792.458
OR = 9.2e-5                         # radiation density today (photons + massless neutrinos), as in the critique script
res = {}

# ---------------------------------------------------------------- expansion histories
FITS = {   # name: (Omega_m, H0 [km/s/Mpc], w0, wa)   DESI DR2 Table V, w0waCDM rows
    "DESI+CMB+Pantheon+": (0.3114, 67.51, -0.838, -0.62),
    "DESI+CMB+Union3":    (0.3275, 65.91, -0.667, -1.09),
    "DESI+CMB+DESY5":     (0.3191, 66.74, -0.752, -0.86),
}
REF = (0.30, 67.4, -1.0, 0.0)      # reference LCDM used by the critique (Omega_m = 0.30, H0 = 67.4)


def fde(z, w0, wa):
    a = 1 / (1 + z)
    return a ** (-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a))


def E(z, Om, w0=-1.0, wa=0.0, rad=0.0):
    return np.sqrt(Om * (1 + z) ** 3 + rad * (1 + z) ** 4 + (1 - Om - rad) * fde(z, w0, wa))


# ---------------------------------------------------------------- A. bound pairs
def orbit_rate(s, Hc=1e-4, norb=200):
    """d ln(orbit radius)/dt in units of Hc for a circular two-body orbit (GM = 1, r = 1) while cells are inserted at rate Hc."""
    def rhs(t, y):
        r3 = np.hypot(y[0], y[1]) ** 3
        return [Hc * y[0] + y[2], Hc * y[1] + y[3], -y[0] / r3 - s * Hc * y[2], -y[1] / r3 - s * Hc * y[3]]
    T = 2 * np.pi * norb
    sol = solve_ivp(rhs, [0, T], [1, 0, 0, 1.0], method="DOP853", rtol=1e-12, atol=1e-14, t_eval=np.linspace(0, T, 4001))
    return np.polyfit(sol.t, np.log(np.hypot(sol.y[0], sol.y[1])), 1)[0] / Hc


H0_per_yr = 67.4 / 3.0857e19 * 3.156e7
A = {"dlnr_dt_over_Hc_s0": orbit_rate(0), "dlnr_dt_over_Hc_s1": orbit_rate(1), "H0_per_yr": H0_per_yr,
     "llr_bound_per_yr": 7.6e-14, "llr_source": "Gdot/G = (7.1 +- 7.6)e-14 /yr, lunar laser ranging, as quoted in arXiv:1812.11181"}
A["widening_per_yr_s0_all_creation"] = A["dlnr_dt_over_Hc_s0"] * H0_per_yr                 # Hc = H0
A["widening_per_yr_s0_dark_only"] = A["dlnr_dt_over_Hc_s0"] * 0.837 * H0_per_yr            # Hc = 0.837 H0 (round 4)
A["widening_per_yr_s1_all_creation"] = abs(A["dlnr_dt_over_Hc_s1"]) * H0_per_yr
res["A_bound_pairs"] = A
print("A. bound pair: d ln r/dt = %+.4f Hc (s = 0), %+.1e Hc (s = 1)" % (A["dlnr_dt_over_Hc_s0"], A["dlnr_dt_over_Hc_s1"]))
print("   s = 0 with all expansion as creation (Hc = H0): orbits widen by %.2e per year; lunar ranging allows about %.1e per year -> excluded by a factor %.0f"
      % (A["widening_per_yr_s0_all_creation"], A["llr_bound_per_yr"], A["widening_per_yr_s0_all_creation"] / A["llr_bound_per_yr"]))
print("   s = 1: numerical drift %.1e per year, i.e. none at the precision of the integration" % A["widening_per_yr_s1_all_creation"])

# ---------------------------------------------------------------- B. speed through the cells
Om, h0 = REF[0], REF[1]
OL = 1 - Om - OR
Eref = lambda z: E(z, Om, rad=OR)


def dprop(z):
    """proper distance at emission of matter we see at redshift z, in c/H0"""
    return quad(lambda x: 1 / Eref(x), 0, z, limit=400)[0] / (1 + z)


ZS = [0.5, 1.0, 2.0, 3.0, 1100.0]
# T1: Riccati  dHc/dt + Hc^2 = Q = OL H0^2 (the LCDM dark part).  Exact solutions (time t since the big bang, HL = sqrt(OL) H0):
#     Hc = HL (constant),   Hc = HL tanh(HL (t - t1)),   Hc = HL coth(HL (t - t1)) with t1 <= 0 (else Hc is infinite at t1 > 0).
HL = np.sqrt(OL)
zgrid = np.concatenate([np.linspace(0.01, 5, 250), np.geomspace(5, 1100, 350)])
dgrid = np.array([dprop(z) for z in zgrid]); Egrid = Eref(zgrid)
age = lambda z: quad(lambda x: 1 / ((1 + x) * Eref(x)), z, np.inf, limit=400)[0]          # cosmic time at redshift z, in 1/H0
tgrid = np.array([age(z) for z in zgrid]); t0 = age(0.0); tZ = {z: age(z) for z in ZS}; dZ = {z: dprop(z) for z in ZS}


def member(kind, t1):
    hc = (lambda t: HL + 0 * t) if kind == "const" else (lambda t: HL * np.tanh(HL * (t - t1))) if kind == "tanh" else (lambda t: HL / np.tanh(HL * (t - t1)))
    u = (Egrid - hc(tgrid)) * dgrid                     # speed through the cells in units of c, on our past light cone
    return {"kind": kind, "t1": float(t1), "hc0": float(hc(np.array(t0))), "max_abs_u": float(np.max(np.abs(u))), "z_of_max": float(zgrid[np.argmax(np.abs(u))]),
            "u_at": {str(z): float((Eref(z) - hc(np.array(tZ[z]))) * dZ[z]) for z in ZS}}


family = [member("tanh", t1) for t1 in np.linspace(-4, 0.9 * t0, 120)] + [member("const", 0.0)] + \
         [member("coth", -t1) for t1 in np.concatenate([np.geomspace(4, 1e-9, 400), [0.0]])]
family.sort(key=lambda f: f["hc0"])
best = min(family, key=lambda f: f["max_abs_u"])
const = [f for f in family if f["kind"] == "const"][0]
res["B_T1_family"] = {"members_scanned": len(family), "hc0_range": [family[0]["hc0"], family[-1]["hc0"]], "constant_rate_member": const, "best_member": best,
                      "note": "u/c = (H - Hc) x proper distance at emission, for matter on our past light cone, 0.01 < z < 1100"}
print("B. T1 (dark part only is creation, gravity pulls matter through the cells; LCDM, Omega_m = 0.30):")
print("   constant-rate member Hc = %.3f H0: u/c = " % const["hc0"] + ", ".join(f"{const['u_at'][str(z)]:.2f} (z={z:g})" for z in ZS))
print("   whole family (%d members, Hc today from %.2f to %.2f H0): the smallest max|u|/c over 0 < z < 1100 is %.1f (reached at z = %.0f), for the %s member with Hc(today) = %.4f H0"
      % (len(family), family[0]["hc0"], family[-1]["hc0"], best["max_abs_u"], best["z_of_max"], best["kind"], best["hc0"]))
print("   that member: u/c = " + ", ".join(f"{best['u_at'][str(z)]:+.2f} (z={z:g})" for z in ZS))

# T2: all expansion is creation.  Shell at comoving radius x: r = a x.  dr/dt = Hc r + u.
#   (i)  background carried by the birth rate alone (no separate pull on the smooth background): du/dt = -s Hc u, so u stays 0.
#   (ii) the same birth rate AND the Newtonian pull of the enclosed mass (double counting): du/dt = -GM/r^2 - Hc u.
def shell_double_count(z_start=1100.0):
    # units H0 = 1, c = 1.  GM/r^3 = Om/2 (1+z_fluid)^3 for the shell's own density, followed self-consistently.
    def rhs(t, y):
        r, u, lna = y                                    # a = scale factor of the CELL network (creation only)
        Hc = Eref(np.exp(-lna) - 1)
        return [Hc * r + u, -GM / r ** 2 - Hc * u, Hc]
    a0 = 1 / (1 + z_start); r0 = a0 * 1e-3; GM = 0.5 * Om * 1e-9            # GM = (Om/2) x^3 with x = 1e-3 (in c/H0)
    tend = quad(lambda z: 1 / ((1 + z) * Eref(z)), 0, z_start, limit=400)[0]
    hit = lambda t, y: y[0] / (np.exp(y[2]) * r0 / a0) - 0.05         # stop when the shell is at 5% of the radius of its original cells
    hit.terminal = True
    s = solve_ivp(rhs, [0, tend], [r0, 0.0, np.log(a0)], method="DOP853", rtol=1e-10, atol=1e-18, dense_output=True, events=hit)
    return s, r0, a0, tend


s, r0, a0, tend = shell_double_count()
tt = np.linspace(0, s.t[-1], 4000); r, u, lna = s.sol(tt)
a_cells = np.exp(lna); ratio = r / (a_cells * r0 / a0)                       # shell radius / radius of its original cells
T2 = {"u_comoving_matter": 0.0, "double_counting": {
    "reaches_today": bool(s.t[-1] >= tend * 0.999),
    "shell_over_cells_at_end": float(ratio[-1]), "cell_redshift_at_end": float(1 / a_cells[-1] - 1),
    "cell_redshift_when_shell_is_half_its_cells": float(1 / a_cells[np.argmax(ratio < 0.5)] - 1) if (ratio < 0.5).any() else None}}
res["B_T2"] = T2
print("   T2 (all expansion is creation): comoving matter sits in its cells, u = 0 at every redshift, by construction.")
print("   T2 with the Newtonian pull of the smooth background kept as well (double counting), started comoving at z = 1100: "
      + ("the matter shell falls through its cells and is at half their radius by cell redshift z = %.0f; it %s" %
         (T2["double_counting"]["cell_redshift_when_shell_is_half_its_cells"], "collapses before today" if not T2["double_counting"]["reaches_today"] else "survives to today")))

# ---------------------------------------------------------------- C. light at one hop per tick (Monte Carlo)
def light_mc(z_src, h_tick=1e-4, delta=1000, nreal=2000, seed=5):
    """Source at redshift z_src in the reference LCDM.  Time unit = tick; H0 = h_tick per tick; cell = one hop.
    Returns expected and simulated arrival time, and the stretch of a pulse pair emitted delta ticks apart."""
    rng = np.random.default_rng(seed)
    ae = 1 / (1 + z_src)
    t_look = quad(lambda z: 1 / ((1 + z) * Eref(z)), 0, z_src, limit=200)[0] / h_tick        # ticks from emission to today
    n_e = quad(lambda z: 1 / Eref(z), 0, z_src, limit=200)[0] / (1 + z_src) / h_tick         # cells between source and us at emission
    nt = int(np.ceil(t_look * 1.2)) + 20 * delta
    sol = solve_ivp(lambda t, y: [h_tick * y[0] * Eref(1 / y[0] - 1)], [0, nt], [ae], t_eval=np.arange(nt + 1), rtol=1e-10, atol=1e-12)
    a = sol.y[0]; H = h_tick * Eref(1 / a - 1)                                               # creation rate per cell of the line, per tick
    n = np.full(nreal, int(round(n_e))); gap = np.zeros(nreal, dtype=np.int64)
    t1 = np.full(nreal, -1); t2 = np.full(nreal, -1)
    for t in range(nt):
        fly1 = t1 < 0
        if t < delta:                                   # second pulse not yet emitted: the gap is everything behind pulse 1
            gap += 1
        n[fly1] -= 1                                    # pulse 1 hops one cell
        t1[fly1 & (n <= 0)] = t + 1
        fly2 = (t >= delta) & (t2 < 0) & ~fly1          # pulse 2 after pulse 1 has landed: it eats the gap
        gap[fly2] -= 1
        t2[fly2 & (gap <= 0)] = t + 1
        n[fly1] += rng.binomial(np.maximum(n[fly1], 0), H[t])      # cells ahead of pulse 1 split
        act = t2 < 0
        gap[act] += rng.binomial(np.maximum(gap[act], 0), H[t])    # cells between the pulses split
        if (t2 >= 0).all():
            break
    okk = t2 >= 0
    stretch = (t2[okk] - t1[okk]) / delta
    # expectation for a pulse pair a finite time apart: both pulses cover the same comoving distance, integral of dt/a
    tg = np.arange(nt + 1); eta = np.concatenate([[0.0], np.cumsum(0.5 * (1 / a[1:] + 1 / a[:-1]))])
    t2_exp = np.interp(np.interp(t_look, tg, eta) + np.interp(delta, tg, eta), eta, tg)
    return {"z_source": z_src, "cells_at_emission": int(round(n_e)), "ticks_expected": float(t_look), "ticks_mc_mean": float(t1[okk].mean()),
            "ticks_mc_sd": float(t1[okk].std()), "pulse_gap_ticks": delta, "stretch_expected": float((t2_exp - t_look) / delta),
            "one_plus_z_instantaneous": float(np.interp(t_look, tg, a) / ae), "stretch_mc_mean": float(stretch.mean()),
            "stretch_mc_sd": float(stretch.std()), "stretch_mc_se": float(stretch.std() / np.sqrt(okk.sum())), "realisations": int(okk.sum())}


res["C_light"] = [light_mc(z) for z in (0.5, 1.0, 2.0, 3.0)]
print("C. light at one hop per tick on a growing line (H0 = 1e-4 per tick; 2000 realisations each):")
for c in res["C_light"]:
    print("   source at z = %.1f, %d cells away at emission: arrival after %.0f ticks, sd %.0f (ODE %.0f); pulses emitted %d ticks apart arrive stretched by %.4f +- %.4f (sd of one pair %.3f); FRW for that pair %.4f; 1 + z = %.4f"
          % (c["z_source"], c["cells_at_emission"], c["ticks_mc_mean"], c["ticks_mc_sd"], c["ticks_expected"], c["pulse_gap_ticks"], c["stretch_mc_mean"],
             c["stretch_mc_se"], c["stretch_mc_sd"], c["stretch_expected"], c["one_plus_z_instantaneous"]))

# ---------------------------------------------------------------- D. distances against DESI DR2 BAO
BAO = [  # tracer, z_eff, DV/rd, err | DM/rd, err, DH/rd, err, r_MH     (DESI DR2, arXiv:2503.14738 Table IV)
    ("BGS", 0.295, (7.942, 0.075), None),
    ("LRG1", 0.510, None, (13.588, 0.167, 21.863, 0.425, -0.459)),
    ("LRG2", 0.706, None, (17.351, 0.177, 19.455, 0.330, -0.404)),
    ("LRG3+ELG1", 0.934, None, (21.576, 0.152, 17.641, 0.193, -0.416)),
    ("ELG2", 1.321, None, (27.601, 0.318, 14.176, 0.221, -0.434)),
    ("QSO", 1.484, None, (30.512, 0.760, 12.817, 0.516, -0.500)),
    ("Lya", 2.330, None, (38.988, 0.531, 8.632, 0.101, -0.431)),
]


def dists(z, Efun):
    """DM, DH in units of c/H0 for a flat model with H(z) = H0 Efun(z)"""
    return quad(lambda x: 1 / Efun(x), 0, z, limit=200)[0], 1 / Efun(z)


def chi2(Efun, scale=None):
    """chi^2 of the 13 DESI numbers; the overall scale c/(H0 rd) is fitted analytically if not given.  Returns chi2, scale."""
    vec, cinv_blocks = [], []
    for name, z, dv, aniso in BAO:
        dm, dh = dists(z, Efun)
        if dv is not None:
            vec.append((np.array([(z * dm * dm * dh) ** (1 / 3)]), np.array([dv[0]]), np.array([[1 / dv[1] ** 2]])))
        else:
            m, sm, h, sh, rr = aniso
            cov = np.array([[sm * sm, rr * sm * sh], [rr * sm * sh, sh * sh]])
            vec.append((np.array([dm, dh]), np.array([m, h]), np.linalg.inv(cov)))
    num = sum(t @ ci @ d for t, d, ci in vec); den = sum(t @ ci @ t for t, d, ci in vec)
    sc = num / den if scale is None else scale
    return float(sum((d - sc * t) @ ci @ (d - sc * t) for t, d, ci in vec)), float(sc)


D = {}
# LCDM-shaped birth history: fit Omega_m and the scale (checks this script against DESI's own BAO-only fit)
fit = minimize(lambda p: chi2(lambda z: E(z, p[0]))[0], [0.3], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8})
c2, sc = chi2(lambda z: E(z, fit.x[0]))
D["lcdm_shaped_fit"] = {"Omega_m": float(fit.x[0]), "h_rd_Mpc": C_KMS / 100 / sc, "chi2": c2, "n_data": 13, "desi_published": {"Omega_m": "0.2975 +- 0.0086", "h_rd_Mpc": "101.54 +- 0.73"}}
fitw = minimize(lambda p: chi2(lambda z: E(z, p[0], p[1], p[2]))[0] if 0.05 < p[0] < 0.9 else 1e9, [0.35, -0.5, -1.5], method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-8, "maxiter": 4000})
c2w, scw = chi2(lambda z: E(z, *fitw.x))
D["w0wa_shaped_free_fit_bao_only"] = {"Omega_m": float(fitw.x[0]), "w0": float(fitw.x[1]), "wa": float(fitw.x[2]), "chi2": c2w, "delta_chi2_vs_lcdm": c2w - c2}
D["histories"] = {}
D["histories"]["constant birth rate (de Sitter)"] = dict(zip(("chi2", "scale"), chi2(lambda z: 1.0 + 0 * z)))
D["histories"]["LCDM-tracking, Omega_m = 0.30 (reference)"] = dict(zip(("chi2", "scale"), chi2(lambda z: E(z, 0.30))))
D["histories"]["LCDM-tracking, Omega_m fitted"] = {"chi2": c2, "scale": sc}
for name, (om, hh, w0, wa) in FITS.items():
    D["histories"][f"{name}-tracking (published Omega_m, w0, wa)"] = dict(zip(("chi2", "scale"), chi2(lambda z: E(z, om, w0, wa))))
# round-4 alternative: creation rate linear in matter density, H/H0 = (1 - x) + x (1+z)^3, x fitted
fx = minimize(lambda p: chi2(lambda z: (1 - p[0]) + p[0] * (1 + z) ** 3)[0], [0.1], method="Nelder-Mead")
D["histories"]["rate linear in matter density, H = H0[(1-x) + x(1+z)^3], x fitted"] = {"chi2": chi2(lambda z: (1 - fx.x[0]) + fx.x[0] * (1 + z) ** 3)[0], "x": float(fx.x[0])}
for v in D["histories"].values():
    if "scale" in v:
        v["h_rd_Mpc"] = C_KMS / 100 / v.pop("scale")
res["D_desi_bao"] = D
print("D. DESI DR2 BAO (13 numbers; overall scale c/(H0 rd) always fitted):")
print("   check of this script: LCDM-shaped history fitted to BAO alone gives Omega_m = %.4f, h rd = %.2f Mpc (DESI: 0.2975 +- 0.0086, 101.54 +- 0.73), chi2 = %.2f"
      % (D["lcdm_shaped_fit"]["Omega_m"], D["lcdm_shaped_fit"]["h_rd_Mpc"], c2))
print("   w0wa-shaped history fitted to BAO alone: Omega_m = %.3f, w0 = %.2f, wa = %.2f, chi2 = %.2f (delta chi2 = %.2f for 2 more parameters)" % (*fitw.x, c2w, c2w - c2))
for k, v in D["histories"].items():
    print("   %-72s chi2 = %8.2f" % (k, v["chi2"]))

# ---------------------------------------------------------------- E. birth-rate history
def interval_gyr(z, Om_, H0_, w0=-1.0, wa=0.0, rad=0.0):
    return GYR_PER_INV_H100 * 100 / H0_ / (3 * E(z, Om_, w0, wa, rad))


Eb = {"reference_LCDM": {"Omega_m": REF[0], "H0": REF[1],
                         "interval_gyr": {str(z): float(interval_gyr(z, REF[0], REF[1], rad=OR)) for z in (0, 0.5, 1, 2, 5, 1100)},
                         "rate_over_today": {str(z): float(E(z, REF[0], rad=OR)) for z in (0.5, 1, 2, 5, 1100)},
                         "far_future_interval_gyr": float(GYR_PER_INV_H100 * 100 / REF[1] / (3 * np.sqrt(1 - REF[0]))),
                         "round4_dark_only_interval_gyr": float(GYR_PER_INV_H100 * 100 / REF[1] / (3 * 0.837))}}
zz = np.linspace(0, 2.5, 501)
for name, (om, hh, w0, wa) in FITS.items():
    Hfit = hh * E(zz, om, w0, wa); Hl = REF[1] * E(zz, REF[0])
    # LCDM with the same Omega_m h^2 and same H0 as the fit would differ only through the dark part: compare dark-energy density history
    f = fde(zz, w0, wa); ipk = int(np.argmax(f))
    Eb[name] = {"Omega_m": om, "H0": hh, "w0": w0, "wa": wa,
                "interval_gyr": {str(z): float(interval_gyr(z, om, hh, w0, wa)) for z in (0, 0.5, 1, 2)},
                "rate_over_today": {str(z): float(E(z, om, w0, wa)) for z in (0.5, 1, 2)},
                "rate_vs_reference_LCDM_percent": {str(z): float(100 * (hh * E(z, om, w0, wa) / (REF[1] * E(z, REF[0])) - 1)) for z in (0, 0.5, 1, 2)},
                "max_abs_rate_difference_percent_0_to_2.5": float(100 * np.max(np.abs(Hfit / Hl - 1))),
                "dark_density_peak": {"z": float(zz[ipk]), "over_today": float(f[ipk])}, "dark_density_at_z2_over_today": float(fde(2.0, w0, wa)),
                "w_crosses_minus1_at_z": float(1 / (1 - (-1 - w0) / wa) - 1)}
res["E_birth_rate"] = Eb
r_ = Eb["reference_LCDM"]
print("E. birth interval per cell if all expansion is creation, 1/(3H) (reference LCDM, H0 = 67.4, Omega_m = 0.30):")
print("   today %.2f Gyr; z = 0.5: %.2f; z = 1: %.2f; z = 2: %.2f; z = 5: %.3f Gyr; z = 1100: %.0f kyr; far future: %.2f Gyr (round-4 dark-only version: %.2f Gyr today)"
      % (r_["interval_gyr"]["0"], r_["interval_gyr"]["0.5"], r_["interval_gyr"]["1"], r_["interval_gyr"]["2"], r_["interval_gyr"]["5"], 1e6 * r_["interval_gyr"]["1100"],
         r_["far_future_interval_gyr"], r_["round4_dark_only_interval_gyr"]))
for name in FITS:
    e = Eb[name]
    print("   %-20s today %.2f Gyr; rate vs reference LCDM: %+.1f%% (z=0), %+.1f%% (0.5), %+.1f%% (1), %+.1f%% (2); dark-energy density peaks at z = %.2f, %.1f%% above today, and is %.0f%% of today's at z = 2"
          % (name, e["interval_gyr"]["0"], *[e["rate_vs_reference_LCDM_percent"][k] for k in ("0", "0.5", "1", "2")], e["dark_density_peak"]["z"],
             100 * (e["dark_density_peak"]["over_today"] - 1), 100 * e["dark_density_at_z2_over_today"]))

json.dump(res, open(f"{OUT}/part3.json", "w"), indent=1)

# ---------------------------------------------------------------- plots
plotstyle.apply()
C = SERIES[:5] + [INK2]            # C[5] = neutral ink for the reference curve

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
zz = np.linspace(0, 3, 400)
ax[0].plot(zz, interval_gyr(zz, REF[0], REF[1]), color=C[5], lw=2, label="LCDM-tracking (reference)")
for i, (name, (om, hh, w0, wa)) in enumerate(FITS.items()):
    ax[0].plot(zz, interval_gyr(zz, om, hh, w0, wa), color=C[i], label=name + "-tracking")
ax[0].axhline(Eb["reference_LCDM"]["round4_dark_only_interval_gyr"], color=C[4], ls=":", label="constant rate, dark part only (round 4)")
ax[0].set_xlabel("redshift z"); ax[0].set_ylabel("birth interval per cell, 1/(3H)  [Gyr]"); ax[0].set_title("Per-cell birth interval if all expansion is creation"); ax[0].legend()
for i, (name, (om, hh, w0, wa)) in enumerate(FITS.items()):
    ax[1].plot(zz, 100 * (hh * E(zz, om, w0, wa) / (REF[1] * E(zz, REF[0])) - 1), color=C[i], label=name)
ax[1].axhline(0, color=C[5], lw=1); ax[1].set_xlabel("redshift z"); ax[1].set_ylabel("birth rate relative to LCDM-tracking  [%]")
ax[1].set_title("Rate history needed for the DESI DR2 w0wa fits"); ax[1].legend()
for i, (name, (om, hh, w0, wa)) in enumerate(FITS.items()):
    ax[2].plot(zz, fde(zz, w0, wa), color=C[i], label=name)
ax[2].axhline(1, color=C[5], lw=1, label="LCDM (constant)"); ax[2].set_xlabel("redshift z"); ax[2].set_ylabel("dark-energy-equivalent density / today")
ax[2].set_title("Non-matter part of (birth rate)$^2$"); ax[2].legend()
plt.tight_layout(); plt.savefig(f"{PLOTS}/part3_rate_history.png", dpi=120); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
zb = np.array([b[1] for b in BAO if b[3]]); dm = np.array([b[3][0] for b in BAO if b[3]]); sm = np.array([b[3][1] for b in BAO if b[3]])
dh = np.array([b[3][2] for b in BAO if b[3]]); sh = np.array([b[3][3] for b in BAO if b[3]])
zz = np.linspace(0.05, 2.6, 300)
base = lambda z: E(z, D["lcdm_shaped_fit"]["Omega_m"]); sc0 = chi2(base)[1]
curves = [("constant birth rate (de Sitter)", lambda z: 1.0 + 0 * z, C[4], "--")] + \
         [(n + "-tracking", (lambda z, p=p: E(z, p[0], p[2], p[3])), C[i], "-") for i, (n, p) in enumerate(FITS.items())]
for k, (lab, key) in enumerate((("$D_M/r_d$", 0), ("$D_H/r_d$", 1))):
    ref = np.array([dists(z, base)[key] for z in zz]) * sc0
    refd = np.array([dists(z, base)[key] for z in zb]) * sc0
    ax[k].errorbar(zb, (dm if key == 0 else dh) / refd - 1, (sm if key == 0 else sh) / refd, fmt="o", color="k", ms=4, label="DESI DR2 BAO")
    ax[k].axhline(0, color=C[5], lw=2, label="LCDM-tracking birth rate (fitted $\\Omega_m$)")
    for lab2, f, col, ls in curves:
        scf = chi2(f)[1]
        ax[k].plot(zz, np.array([dists(z, f)[key] for z in zz]) * scf / ref - 1, color=col, ls=ls, label=lab2)
    ax[k].set_ylim(-0.12, 0.12); ax[k].set_xlabel("redshift z"); ax[k].set_ylabel(lab + " relative to LCDM-tracking"); ax[k].set_title(lab + ": model light rule vs DESI")
ax[0].legend(fontsize=7)
ax[2].semilogy([f["hc0"] for f in family], [f["max_abs_u"] for f in family], color=C[0], label="max over 0 < z < 1100")
for z, col in ((1.0, C[2]), (2.0, C[3])):
    ax[2].semilogy([f["hc0"] for f in family], [abs(f["u_at"][str(z)]) + 1e-4 for f in family], color=col, ls="--", label=f"at z = {z:g}")
ax[2].set_xlim(0.3, 1.3)
ax[2].axhline(1, color=INK2, lw=1); ax[2].text(1.29, 1.6, "speed of light", color=INK2, ha="right")
ax[2].set_xlabel("creation rate today, Hc/H0 (labels the Riccati family)"); ax[2].set_ylabel("|speed of matter through the cells| / c")
ax[2].set_title("Dark-part-only creation: every member is superluminal"); ax[2].legend(loc="lower left")
plt.tight_layout(); plt.savefig(f"{PLOTS}/part3_distance_and_speed.png", dpi=120); plt.close()

# orbit test figure (bound vs unbound, with and without dilution)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
Hc = 2e-3
for s_, col in ((0, C[1]), (1, C[0])):
    rhs = lambda t, y: [Hc * y[0] + y[2], Hc * y[1] + y[3], -y[0] / np.hypot(y[0], y[1]) ** 3 - s_ * Hc * y[2], -y[1] / np.hypot(y[0], y[1]) ** 3 - s_ * Hc * y[3]]
    so = solve_ivp(rhs, [0, 400], [1, 0, 0, 1.0], method="DOP853", rtol=1e-11, atol=1e-13, t_eval=np.linspace(0, 400, 4000))
    ax[0].plot(so.t / (2 * np.pi), np.hypot(so.y[0], so.y[1]), color=col, label=f"bound pair, s = {s_}" + (" (velocity untouched)" if s_ == 0 else " (velocity diluted)"))
    rhs2 = lambda t, y: [Hc * y[0] + y[1], -1e-9 / y[0] ** 2 - s_ * Hc * y[1]]
    so2 = solve_ivp(rhs2, [0, 400], [1.0, 0.0], rtol=1e-10, atol=1e-13, t_eval=np.linspace(0, 400, 400))
    ax[1].semilogy(so2.t * Hc, so2.y[0], color=col, label=f"unbound pair, s = {s_}")
ax[1].semilogy(np.linspace(0, 0.8, 50), np.exp(np.linspace(0, 0.8, 50)), "k:", label="exp(Hc t)")
ax[0].set_xlabel("orbits"); ax[0].set_ylabel("separation"); ax[0].set_title("Bound pair while cells are inserted (Hc = 0.002 per unit time)"); ax[0].legend()
ax[1].set_xlabel("Hc t"); ax[1].set_ylabel("separation"); ax[1].set_title("Unbound pair recedes with the cells"); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{PLOTS}/part3_orbit_test.png", dpi=120); plt.close()
print("plots: part3_rate_history.png, part3_distance_and_speed.png, part3_orbit_test.png")
