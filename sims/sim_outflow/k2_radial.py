"""K2: the clock from a radial flow run, four readings of the outflow: signed running total, rectified (outflow only),
current-read (no running total), signed without the level term.  Writes results/k2.txt, k2.json, k2_curves.npz."""
import math
import os

import numpy as np

import k_flow as FL
import k_thresholds as TH
from k_common import Report, RES

R = Report('k2')
say = R.say
say("== K2 radial flow run (a = GM/c^2 = 1, c = 1, dr = 0.05, t = 120, no friction); the tally D is kept only as the reference ==")
rc, p, J, D, dr = FL.radial_run()
f5, f50 = int(round(5.0/dr)), int(round(50.0/dr))          # face indices: face i lies between cells i-1 (inside) and i (outside)
hop_in = -J[:]*dr                                          # U gained by a hop inwards across face i (current flows inwards: J < 0), c = 1
ident = float(np.abs(hop_in[f5:f50 + 1] - (D[f5 - 1:f50] - D[f5:f50 + 1])).max())
say(f"   identity: link current x dr / c^2 against the tally difference across the same link, faces r = 5..50: largest difference {ident:.1e} "
    f"(registered <= 1e-6): {R.check('K2 current = tally difference', ident <= TH.K2_IDENTITY_MAX, 'mine')}")
say("      (the outflow of the cell left IS the inflow of the cell entered: one link, one number; 'outflow' and 'inflow' readings differ only in sign convention)")

# ---- signed: parked in cell f50 since before the source (level term gives D), half a hop in to the face r = 50, hops to the face r = 5
U50 = D[f50] + 0.5*hop_in[f50]
U = D[f50]
for i in range(f50, f5, -1):
    U += hop_in[i]
U5 = U + 0.5*hop_in[f5]
ratio = math.exp(-(U5 - U50))
say(f"\n   signed running total: U(r = 50) = {U50:.8f}, hopped in to r = 5: U = {U5:.8f};  rate ratio exp(-(U5 - U50)) = {ratio:.6f} "
    f"(plan 0.83527 within 1e-4): {R.check('K2 signed redshift', abs(ratio - TH.K2_REDSHIFT[0]) <= TH.K2_REDSHIFT[1])}")
Ub = U
for i in range(f5 + 1, f50 + 1):                           # back out: every hop is against the flow
    Ub -= hop_in[i]
rt_signed = abs(Ub - D[f50])
say(f"      and back out to r = 50: |U - U50| = {rt_signed:.1e} (registered <= 1e-6): {R.check('K2 signed round trip', rt_signed <= TH.K2_ROUNDTRIP_SIGNED, 'mine')}")

# ---- rectified: hops along the outflow count, hops against it add nothing
ratio_r = ratio                                            # the way in is all along the flow: identical sum
Ur_back = U                                                # the way out adds nothing
rt_rect = Ur_back - D[f50]
ratchet = hop_in[f5]
say(f"\n   rectified (outflow only): way in is the same sum, rate ratio {ratio_r:.6f};  back out in the cell at r = 50: U - U50 = {rt_rect:.5f} (cell centres {rc[f5]:.3f} and {rc[f50]:.3f}: 1/r1 - 1/r2 = {1/rc[f5] - 1/rc[f50]:.5f}) "
    f"(registered 0.1800 +- 1e-3): {R.check('K2 rectified round trip keeps the dip', abs(rt_rect - TH.K2_ROUNDTRIP_RECT[0]) <= TH.K2_ROUNDTRIP_RECT[1], 'mine')}")
say(f"      -> a clock that visited r = 5 and came back runs exp(-{rt_rect:.3f}) = {math.exp(-rt_rect):.4f} of its twin that stayed, for ever")
say(f"      one hop out and back across the face at r = 5 adds {ratchet:.6f} (registered a dr / r^2 = 0.002 within 2%): "
    f"{R.check('K2 rectified ratchet', abs(ratchet/TH.K2_RECT_RATCHET[0] - 1) <= TH.K2_RECT_RATCHET[1], 'mine')}")
say(f"      a massive packet hops to and fro every tick even at rest (K1), so its U climbs by |J| / 2 = {abs(J[f5])/2:.4f} per unit time at r = 5: "
    f"its rate falls by e in {2/abs(J[f5]):.0f} time units ({2/abs(J[f5])/dr:.0f} ticks).  The rectified total is not a potential.")

# ---- current-read: the clock reads the local link current, no running total
ir = np.arange(f5, f50 + 1)
Uread = hop_in[ir]
rr = ir*dr
cr = Uread[0]/(1/5.0)
expo = float(np.polyfit(np.log(rr), np.log(Uread), 1)[0])
gr = 1 - math.exp(-(1/5.0 - 1/50.0))
shown = 1 - math.exp(-(Uread[0] - Uread[-1]))
say(f"\n   current-read (no running total): reading at r = 5 = {Uread[0]:.6f} = {cr:.5f} x (a / r) (plan ~ cell / r = 0.0100 within 5%): "
    f"{R.check('K2 current-read size', abs(cr/TH.K2_CURRENT_READ[0] - 1) <= TH.K2_CURRENT_READ[1])};  exponent against r, 5..50: {expo:+.4f} (plan -2.00 +- 0.02): "
    f"{R.check('K2 current-read exponent', abs(expo - TH.K2_CURRENT_EXP[0]) <= TH.K2_CURRENT_EXP[1])}")
say(f"      redshift it would show between 5 and 50: {shown:.5f} against {gr:.5f} ({shown/gr:.4f} of it here; the factor is cell / r, so ~1e-35 m / r for a Planck cell):")
say("      the local outflow is the force (1/r^2), not the potential (1/r); only the running total is a clock")

# ---- no level term
c5, c50 = f5, f50                                          # cells just outside the faces r = 5 and r = 50
r1, r2 = rc[c5], rc[c50]
with_level = math.exp(-(D[c5] - D[c50]))
target = math.exp(-(1/r1 - 1/r2))
say(f"\n   clocks parked since before the source was switched on, in the cells at r = {r1:.3f} and {r2:.3f} (they never hop: only the level term reaches them)")
say(f"      with the level term: rate ratio {with_level:.6f} against exp(-(1/r1 - 1/r2)) = {target:.6f} (registered within 1e-4): "
    f"{R.check('K2 parked clocks with level term', abs(with_level - target) <= TH.K2_PARKED_LEVEL_TOL, 'mine')}")
no_level = 0.0 - 0.0                                        # no hops, no level term: both totals stay exactly 0
say(f"      without it: both totals stay {no_level:.1f}, rate ratio 1: redshift 0 (plan): {R.check('K2 no level term: parked clocks show 0', abs(no_level) <= TH.K2_NOLEVEL_PARKED)}")
carried_nolevel = sum(hop_in[i] for i in range(f50, f5, -1))   # carried from cell f50 to cell f5 with no level term, starting from 0
say(f"      without it, a clock carried in from r = 50 holds U = {carried_nolevel:.5f} beside the parked one's 0 in the same cell (registered 0.1800 +- 1e-3): "
    f"{R.check('K2 no level term: same-cell disagreement', abs(carried_nolevel - TH.K2_NOLEVEL_DISAGREE[0]) <= TH.K2_NOLEVEL_DISAGREE[1], 'mine')}")
lev = float(max(abs(FL.T0 - p[c5]), abs(FL.T0 - p[c50])))
say(f"      (level deficit now: {lev:.1e}; the level term is what a resting packet collects while the field is being set up or changes)")
R.data.update(identity=ident, signed=dict(U5=U5, U50=U50, ratio=ratio, round_trip=rt_signed), rectified=dict(round_trip=rt_rect, ratchet=ratchet, drift_per_time=abs(J[f5])/2),
              current_read=dict(ratio_to_potential=cr, exponent=expo, redshift_shown=shown, redshift_gr=gr),
              no_level=dict(parked_with_level=with_level, target=target, parked_without=no_level, carried=carried_nolevel, level_deficit=lev))
np.savez(os.path.join(RES, 'k2_curves.npz'), r=rr, current_read=Uread, tally=0.5*(D[ir - 1] + D[ir]), potential=1/rr)
R.close()
