"""Contingency only (the window did not close): what each candidate repair would buy for the one measurement that
WOULD close the window if it came out positive (the 1e-14 kg, 250 um, 2.5 s gravity-entanglement mass), and its cost.

Not pre-registered (written after audit.py was run).  No engine-level signalling test is run here: repairs (a), (b)
and (c) only reprocess or re-weight the same public record with the amplitude update kept, so Plan D's no-signalling
argument is untouched; what is computed is how much dephasing each removes and what it does to tested gravity.
Run: python3 repairs.py -> results/repairs.json, repairs.txt
"""
import json, math, os
import numpy as np
from scipy.optimize import brentq

import inputs as IN
import audit as AU
from inputs import G, HBAR, M0, FOURPI32

HERE = os.path.dirname(os.path.abspath(__file__))
LINES = []


def say(s=''):
    LINES.append(s); print(s, flush=True)


def main():
    out = {}
    e = IN.PROPOSALS[0]; m, dx, tau, R = e['m'], e['dx'], e['tau'], e['R']
    R0 = 4.216965034285822e-05                                    # top grid point of the window (smallest loss)
    A = (m/M0)**2*AU.F_sphere(dx, R0, R)                          # back-action per lambda
    Bn = (m*m*G*G/(2*HBAR**2))*(M0**2/(4*FOURPI32*R0**3))*AU.J_sphere(dx, R0, R)   # noise times lambda
    E0 = 2*math.sqrt(A*Bn)*tau
    say('== contingency: the 1e-14 kg / 250 um / 2.5 s mass at R0 = 42.2 um (best point of the window) ==')
    say(f'   rule as it stands: smallest exponent at any lambda {E0:.3f} -> loss {1 - math.exp(-E0):.3f}; a visible fringe (loss <= 0.5) needs the noise term cut to')
    fneed = (math.log(2)/E0)**2
    say(f'   {fneed:.4f} of its value (back-action and lambda re-optimised)')
    out['baseline'] = dict(exponent=E0, loss=1 - math.exp(-E0), noise_factor_needed=fneed)

    # (a) the clock reads the record averaged over a time Ts (one-pole filter): phase variance over tau is multiplied by
    #     f = 1 - (Ts/tau)(1 - exp(-tau/Ts))
    f = lambda Ts: 1 - (Ts/tau)*(-math.expm1(-tau/Ts))
    Ts = brentq(lambda x: f(x) - fneed, 1e-3, 1e6)
    # Monte Carlo of the factor (Ornstein-Uhlenbeck record, exact discretisation), at Ts = tau and at the solved Ts
    rng = np.random.default_rng(IN.SEED); mc = []
    for T_s in (tau, Ts):
        n, dt = 400, tau/400; nrec = 40000
        a = math.exp(-dt/T_s)
        x = rng.standard_normal(nrec)*math.sqrt(1/(2*T_s))        # stationary: variance S/(2 Ts), S = 1
        tot = np.zeros(nrec)
        for _ in range(n):
            xn = a*x + math.sqrt((1 - a*a)/(2*T_s))*rng.standard_normal(nrec)
            tot += 0.5*(x + xn)*dt; x = xn
        mc.append((T_s, float(tot.var()/tau), f(T_s), float(tot.var()/tau*math.sqrt(2/nrec))))
    say(f'   (a) clock reads a time-averaged record: needs an averaging time of {Ts:.1f} s ({Ts/tau:.1f} x the run).  Averaging shorter than the run does nothing')
    say(f'       (factor at Ts = 0.01 s: {f(0.01):.4f}; 0.1 s: {f(0.1):.4f}; 1 s: {f(1.0):.4f}).  Monte Carlo of the factor: '
        + '; '.join(f'Ts = {t:.1f} s: {v:.4f} +- {er:.4f} (formula {ff:.4f})' for t, v, ff, er in mc))
    say(f'       cost: gravity would answer a moved source only after ~{Ts:.0f} s.  No signalling is reopened (same record, later).')
    att = 1/math.sqrt(1 + (2*math.pi*12.7e-3*Ts)**2)
    say(f'       e.g. a source mass modulated at 12.7 mHz (Westphal et al. 2021, 90 mg gold spheres; frequency via arXiv:2611.38148) would show {att:.2f} of its')
    say('       Newtonian signal; that measurement agreed with Newton at the ~10% level (recalled, not looked up).')
    lpf_factor = 1/(1 + (2*math.pi*2e-3*Ts)**2)
    say(f'       the LISA Pathfinder noise power at 2 mHz would drop by x{lpf_factor:.3f}, so the window\'s lower edge barely moves.')
    out['a_time_average'] = dict(Ts_needed=Ts, mc=mc, lpf_power_factor_2mHz=lpf_factor, signal_left_at_12p7mHz=att)

    # (b) the record's gravity is coarse-grained in space over Ls (Gaussian): noise spectrum cut at sqrt(R0^2 + Ls^2), back-action unchanged
    J0 = AU.J_sphere(dx, R0, R)
    g = lambda Ls: AU.J_sphere(dx, math.sqrt(R0*R0 + Ls*Ls), R)/J0 - fneed
    Ls = brentq(g, 1e-6, 1.0)
    say(f'   (b) record gravity coarse-grained over a length Ls: needs Ls = {Ls*1e3:.2f} mm ({Ls/dx:.1f} x the superposition size; factor at Ls = 52 um: '
        f'{AU.J_sphere(dx, math.sqrt(R0*R0 + (52e-6)**2), R)/J0:.3f}).')
    say(f'       cost: the mean field is smoothed by the same kernel, and Newton\'s 1/r^2 is verified down to 52 um (looked up in Plan D).  No signalling reopened.')
    out['b_space_average'] = dict(Ls_needed=Ls, factor_at_52um=AU.J_sphere(dx, math.sqrt(R0*R0 + (52e-6)**2), R)/J0)

    # (c) burn rate allowed to depend on scale, lambda(k): the mode-by-mode optimum (lambda ~ 1/k^2) is the decoherence-diffusion floor
    fl = G*m*m/(math.sqrt(math.pi)*HBAR*R0)*(1 - math.sqrt(math.pi)*R0/dx*math.erf(dx/(2*R0)))
    say(f'   (c) scale-dependent burn rate, best possible spectrum: exponent {fl*tau:.3f} -> loss {1 - math.exp(-fl*tau):.3f} (from {1 - math.exp(-E0):.3f}).')
    say('       This is the floor for ANY rule in which gravity follows a record and the amplitude table is updated; Plan D\'s inequality')
    ck = json.load(open(os.path.join(HERE, 'results', 'check.json')))['B2_record']['products']
    say(f'       Gamma x sigma^2 >= 1/8 is already saturated by the floor-dominated rule (sim_burns window.txt: 0.1250; here check B2, two cells: '
        f'{ck[0][2]:.4f} at b = {ck[0][0]} falling to {ck[-1][2]:.4f} = 2 x {ck[-1][2]/2:.4f} at b = {ck[-1][0]}),')
    say('       so going lower means gravity carrying more which-branch information than the update accounts for: signalling reopens.')
    out['c_best_spectrum'] = dict(exponent=fl*tau, loss=1 - math.exp(-fl*tau))

    # (d) separate informative rates for light and matter
    z = np.load(os.path.join(HERE, '..', 'sim_edge', 'results', 'item1_map.npz'))
    lR, lL = z['lR'], z['G_lr']; i = int(np.argmin(np.abs(lR - math.log10(R0)))); lam = 10.0**lL
    idx = np.nonzero(z['G_left'][i] > 0)[0]; idD = np.nonzero(z['G_inD'][i] > 0)[0]
    lopt = math.sqrt(Bn/A)
    Ewin = float(np.min((A*lam[idx] + Bn/lam[idx])*tau)); EwinD = float(np.min((A*lam[idD] + Bn/lam[idD])*tau))
    say(f'   (d) separate burn rates for light and matter: the best lambda for this mass, {lopt:.2e} /s, already lies inside the window')
    say(f'       ({lam[idx[0]]:.1e} .. {lam[idx[-1]]:.1e} /s with the photon limits, .. {lam[idD[-1]]:.1e} without).  Smallest exponent: {Ewin:.3f} with the photon limits,')
    say(f'       {EwinD:.3f} without, {E0:.3f} with no limit at all: lifting the photon limits changes nothing.  A second record for light would ADD its noise.')
    out['d_split_rates'] = dict(lam_opt=lopt, exp_with_photon_limits=Ewin, exp_without=EwinD, exp_unconstrained=E0)
    d = json.load(open(os.path.join(HERE, '..', 'sim_edge2', 'results', 'itemD.json')))
    say(f"   (e) mass does not feel its own record (sim_edge2 item D): loss {d['headline']['own_record_left_out']['loss']:.3f} instead of {d['headline']['own_record']['loss']:.3f}.")
    out['e_own_record'] = d['headline']['own_record_left_out']['loss']
    json.dump(out, open(os.path.join(HERE, 'results', 'repairs.json'), 'w'), indent=1)
    open(os.path.join(HERE, 'results', 'repairs.txt'), 'w').write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
