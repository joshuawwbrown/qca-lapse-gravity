"""PRE-REGISTRATION, Plan WY (sim_wilson_y): a Wilson gadget along y with a seam rule, to gap the Y = (0, pi) copy as well.
Written BEFORE any seam-algebra / time-domain run of this study (results/prereg_written.txt).  Seen beforehand:
sim_wilson/results/w1.txt, td.txt, reg1d.txt (x gadget: H, X, M gapped; Y an exact copy, sigma_Y = 0.048 q^3) and ONE free-walk
band scan made here (y_scan.py -> results/scan.txt; no seam): placement B with rho_x = rho_y = 0.3 gave the largest gap (0.62) and cx = cy.

THE TERM.  y-movers a = p1 - i p2 (up), b = p1 + i p2 (down).  The lazy-shift gadget g = La R La^-1 R^-1 is rewritten WITHOUT shifts:
   La R La^-1 = cos(rho) + i sin(rho) B_up,   B_up = the swap of a(row y + 1) with b(row y) on every vertical bond   (an involution)
   La^-1 R La = cos(rho) + i sin(rho) B_dn,   B_dn = the swap of a(row y) with b(row y + 1)
   R^-1       = cos(rho) - i sin(rho) X,      X    = the swap of a with b in the same cell
   G2y = (cos + i sin B_up) R^-1 (cos + i sin B_dn) R^-1     (= the registered G2 of sim_wilson with x -> y on a regular mesh)
 so G2y is unitary on ANY mesh as soon as B_up, B_dn are real symmetric, and exact on the rest state as soon as B 1 = 1.
 SEAM RULE (new, local to the splice block of L parents / L + 1 children, rules S-cos-L):
   H0 = [[n n^T, V], [V^T, 0]] on (children, parents), V, n = the isometry and unpaired mode of the splice rule (H0^2 = 1, symmetric);
   s = the normalised projection of the uniform vector onto the +1 space of H0; E = exp(K), K antisymmetric nearest-neighbour along
   the zig-zag (the construction of the splice's rest-state fix), solved for E s = 1;   H = E H0 E^T  (H^2 = 1, H 1 = 1).
   If the nearest-neighbour solve does not converge to 1e-13: fallback = one rank-2 rotation over the block taking s to 1 (stated in the report).
   B_up uses H on (a of the children, b of the parents), B_dn on (b of the children, a of the parents).
   Walls: a slot without a partner (top / bottom row) gets B = +1.
 TICK (placement B):  Sy C Sy C G2y  Sx C Sx C G2x,   RHO_X = RHO_Y = 0.3.  rho_y = 0 gives the tick of sim_wilson back.

EXPECTATIONS (windows fixed here)
 Y1 free band (240 x 240 k points; th = 0, 0.003125, 0.0125, 0.05, 0.1): |E(0) - 4 th| <= 1e-12;  smallest |E| outside the G box
    (|kx|, |ky| < pi/4) >= 0.5 for th <= 0.05;  E(Y) >= 1.0;  cone isotropy: speed at 8 directions within 1e-6 relative of each other.
 Y2 seam algebra (S-cos-12, S-cos-16): |H - H^T|, |H^2 - 1|, |H 1 - 1| <= 1e-12.
 Y3 time domain, sparse-matrix stepper written here: (a) at rho = (0, 0) it equals sim_floor's C stepper (random state, mesh with one
    start, 5 ticks) to 1e-12; (b) in the bulk of a mesh without a start it equals the Bloch tick of y_gadget.py to 1e-12;
    (c) rest state after 50 ticks <= 1e-12 and norm error <= 1e-12 (th = 0.0125, 0.1, 0.2; both rules; mesh with one start);
    (d) with rho = (0.3, 0) and the packet of sim_wilson's W6b (S-cos-12) it reproduces the stored 'left the incident channel'
        1.00039e-04 within 1e-5 relative and '|k_x| > pi/4' 1.701e-12 within 10 %.
 Y4 massive packet through one seam (th = 0.05, q0 = 0.115, sigma_y = 8/q0, packet 7 sigma from seam and walls, N = 128, both rules),
    three ticks: rho = (0, 0), (0.3, 0), (0.3, 0.3).  Reading: 2D spectrum of each regular block, rows tapered (Hann^2), in boxes of
    width pi/2: G, Y, X, M, H (4 boxes), other (8 boxes).
    - rho (0.3, 0): Y-box probability within a factor 3 of rho (0, 0) (the copy is still there), X + M + H + other <= 0.1 x rho (0, 0).
    - rho (0.3, 0.3): Y-box probability <= 1e-2 x the rho (0.3, 0) value; X + M + H + other <= 0.1 x rho (0, 0);
      nothing outside the G box above 1e-10 absolute.  (Exactly 0 is the claim for the stationary flux: no propagating state outside
      the G box below the gap, Y1; the time domain can only show a floor set by the non-propagating field next to the seam.)
    - same-valley scattering ('left the incident channel', k_x != 0): rho (0.3, 0.3) within a factor 2 of rho (0.3, 0).
    - norm error <= 1e-12 in every run; the same packet on a mesh without a start: left <= 1e-20.
    RIVALS registered: (i) the new seam matrices H are a strong extra scatterer: 'left' grows by more than a factor 2 (then the gadget
    gaps Y but costs same-valley scattering: reported as such); (ii) the y gadget binds probability at the seam (states inside the gap):
    probability within 20 rows of the seam after the passage > 1e-6 x... read out as an absolute number and against the no-seam mesh.
 NOT redone here (stated, not claimed): the frequency-domain sigma tables of w1.txt with the y gadget (the transfer matrix of g_lib is
 nearest-row; G2y couples rows up to 2 apart), the 1D regressions W7 (free fall, composite, gravimeter).
 Verdict rule: 'Y gapped on the graded mesh' only if Y2, Y3a-c hold AND the Y ratio of Y4 holds for both rules.
"""
import os, time
HERE = os.path.dirname(os.path.abspath(__file__))
RHO = 0.3
RULES = ['S-cos-12', 'S-cos-16']
TH, Q0 = 0.05, 0.115
if __name__ == '__main__':
    stamp = os.path.join(HERE, 'results', 'prereg_written.txt')
    if not os.path.exists(stamp):
        open(stamp, 'w').write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + '\n')
    print(open(stamp).read().strip())
