/* pair.c -- two walkers on a ring of N cells, coin world (Plan L; adapted from sim_outflow/twobody.c, which is not modified).
 * psi[comp][x1][x2], complex as (re, im), comp = 2 c1 + c2, c = 0: R (hops +1), 1: L (hops -1).  Per step: coin
 * [[cos, i sin], [i sin, cos]] on each walker with the angle of its own cell, then the contact phase ph[x] if x1 == x2 == x
 * AND the movers are opposite (comp 1 = RL, 2 = LR), then both hop.  Both walkers start on even cells; nsteps must be even. */
#include <stddef.h>
void evolve_opp(double *psi, double *buf, long N, long nsteps, const double *c, const double *s, const double *phr, const double *phi) {
    double *cur = psi, *nxt = buf;
    size_t NN2 = (size_t)N * N * 2;
    for (long t = 0; t < nsteps; t++) {
        long par = t & 1;
        for (long x1 = par; x1 < N; x1 += 2) {
            double c1 = c[x1], s1 = s[x1];
            long x1p = x1 + 1 == N ? 0 : x1 + 1, x1m = x1 == 0 ? N - 1 : x1 - 1;
            for (long x2 = par; x2 < N; x2 += 2) {
                double c2 = c[x2], s2 = s[x2];
                size_t i = ((size_t)x1 * N + x2) * 2;
                double ar[4], ai[4], br[4], bi[4];
                for (int k = 0; k < 4; k++) { ar[k] = cur[k * NN2 + i]; ai[k] = cur[k * NN2 + i + 1]; }
                br[0] = c1 * ar[0] - s1 * ai[2]; bi[0] = c1 * ai[0] + s1 * ar[2];
                br[2] = -s1 * ai[0] + c1 * ar[2]; bi[2] = s1 * ar[0] + c1 * ai[2];
                br[1] = c1 * ar[1] - s1 * ai[3]; bi[1] = c1 * ai[1] + s1 * ar[3];
                br[3] = -s1 * ai[1] + c1 * ar[3]; bi[3] = s1 * ar[1] + c1 * ai[3];
                ar[0] = c2 * br[0] - s2 * bi[1]; ai[0] = c2 * bi[0] + s2 * br[1];
                ar[1] = -s2 * bi[0] + c2 * br[1]; ai[1] = s2 * br[0] + c2 * bi[1];
                ar[2] = c2 * br[2] - s2 * bi[3]; ai[2] = c2 * bi[2] + s2 * br[3];
                ar[3] = -s2 * bi[2] + c2 * br[3]; ai[3] = s2 * br[2] + c2 * bi[3];
                if (x1 == x2) {
                    double pr = phr[x1], pi = phi[x1];
                    for (int k = 1; k < 3; k++) { double r = ar[k] * pr - ai[k] * pi, m = ar[k] * pi + ai[k] * pr; ar[k] = r; ai[k] = m; }
                }
                long x2p = x2 + 1 == N ? 0 : x2 + 1, x2m = x2 == 0 ? N - 1 : x2 - 1;
                size_t j;
                j = ((size_t)x1p * N + x2p) * 2; nxt[j] = ar[0]; nxt[j + 1] = ai[0];
                j = ((size_t)x1p * N + x2m) * 2; nxt[NN2 + j] = ar[1]; nxt[NN2 + j + 1] = ai[1];
                j = ((size_t)x1m * N + x2p) * 2; nxt[2 * NN2 + j] = ar[2]; nxt[2 * NN2 + j + 1] = ai[2];
                j = ((size_t)x1m * N + x2m) * 2; nxt[3 * NN2 + j] = ar[3]; nxt[3 * NN2 + j + 1] = ai[3];
            }
        }
        double *tmp = cur; cur = nxt; nxt = tmp;
    }
}
