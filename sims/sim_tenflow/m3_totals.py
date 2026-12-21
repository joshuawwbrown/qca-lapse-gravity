"""M3 (plan V2 items 3 and 4): how the mesh and the packets read the ten running totals.  Algebra check plus the stored
ten-flow numbers (cited from sim_sm and sim_edge; not rerun)."""
import os
import re

import numpy as np

import m_thresholds as TH
from m_common import Report

R = Report('m3')
say = R.say
eta = np.diag([-1.0, 1.0, 1.0, 1.0])


def trace_reverse(hbar):
    return hbar - 0.5*eta*np.trace(eta @ hbar)              # h = hbar - eta hbar^lambda_lambda / 2  (eta^-1 = eta)


say("== M3 the ten totals -> clock and mesh ==")
U = 1e-3
# static mass: only the energy species is fed, total 4U (sim_sm convention: hbar_00 = 4U)
h = trace_reverse(np.diag([4*U, 0, 0, 0]))
err = max(abs(h[0, 0] - 2*U), np.abs(h[1:, 1:] - 2*U*np.eye(3)).max(), np.abs(h[0, 1:]).max())
say(f"   static mass, energy total 4U: trace reversal gives h_00 = {h[0, 0]/U:.3f} U (clock f = 1 - U) and h_ij = {h[1, 1]/U:.3f} U delta_ij (stretch); "
    f"error {err:.1e} (<= {TH.M3_TRACE}): {R.check('M3 trace reversal, static mass', err <= TH.M3_TRACE)}")
say("      mesh reading: cells per far-coordinate length along axis i = (1 + h_00/2)(1 + h_ii/2) -> 1 + 2U = f^-2 for a static mass:")
say("      half from the clock (ticks are global, so the slower local clock shows up as a shorter cell) and half from the stretch.")
# moving mass, velocity v along x (first order in v for the shift, second for the stretch)
v = 0.3
u = np.array([1.0, v, 0, 0])
hb = 4*U*np.outer(u, u)
hb[0, 1:] *= -1
hb[1:, 0] *= -1                                           # hbar_0i = -4 U v_i
h = trace_reverse(hb)
say(f"   mass moving at v = {v} along x: h_0x = {h[0, 1]/U:+.3f} U (shift, -4 U v), h_xx = {h[1, 1]/U:.3f} U, h_yy = {h[2, 2]/U:.3f} U (2U(1 + v^2), 2U(1 - v^2)), "
    f"h_xx - h_yy = {(h[1, 1] - h[2, 2])/U:+.3f} U (momentum-flux species, 4 U v^2)")
e1 = max(abs(h[0, 1] + 4*U*v), abs(h[1, 1] - h[2, 2] - 4*U*v*v))
say(f"      error {e1:.1e}: {R.check('M3 trace reversal, moving mass', e1 <= TH.M3_TRACE)}")
say("""   Reading rule (statement, not a simulation):
     * The clock (coin angle m f per tick) is the only total a packet reads directly: f = 1 - h_00/2.
     * The six stretch totals h_ij are NOT read by packets.  They are read by the mesh: the number of cells per coordinate length
       along axis i is set by h_ii (static mass: 2U on every axis, from the energy species by trace reversal), and packets
       feel it only by hopping one cell per tick on whatever cells are there (M1, M2).
     * Off-diagonal stretch (h_xy; the cross wave) needs columns that lean, i.e. re-linking of diagonal neighbours; a wave's
       plus part needs cells added along x while removed along y at the wave frequency (the insertion map of M4b).
     * The three shift totals h_0i need the mesh to move: cells re-linked along i at speed ~ h_0i (frame dragging).  Not built here.
     So only 1 + 3 of the ten (clock, three diagonal stretches) are covered by a static graded mesh; shift and waves need a
     time-dependent mesh, whose cost is the insertion heating of M4b.""")
say("\n== stored ten-flow results (cited, not rerun; plan V2 item 4) ==")
for fn, pat in ((os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_sm/results/t2.txt'), r'Lense-Thirring ratio|ratio 1\.00|largest non-tensor share'),
                (os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_edge/results/item2.txt'), r'0\.988')):
    if os.path.exists(fn):
        for line in open(fn):
            if re.search(pat, line):
                say(f"   {os.path.relpath(fn, '..')}: {line.strip()[:230]}")
R.close()
