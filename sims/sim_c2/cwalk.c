/* cwalk.c -- 1D two-amplitude walk with a coin angle given per cell (C2 design study; own code, same step as
 * sim_edge4/item8/walk.c mode 0).  psi: 4 arrays of N complex (re, im interleaved): [state 0: R, L][state 1: R, L].
 * Per step: (R, L) <- [[c, i s], [i s, c]] (R, L) in each cell, then R hops +1 and L hops -1 on a ring. */
#include <stdlib.h>
#include <string.h>
void evolve(double *psi, long N, long nsteps, const double *c, const double *s) {
    double *buf = malloc((size_t)4 * N * 16);
    double *cur = psi, *nxt = buf;
    for (long t = 0; t < nsteps; t++) {
        for (int st = 0; st < 2; st++) {
            const double *R = cur + (size_t)(2 * st) * 2 * N, *L = cur + (size_t)(2 * st + 1) * 2 * N;
            double *Rn = nxt + (size_t)(2 * st) * 2 * N, *Ln = nxt + (size_t)(2 * st + 1) * 2 * N;
            for (long x = 0; x < N; x++) {
                double cr = c[x], sn = s[x], rr = R[2 * x], ri = R[2 * x + 1], lr = L[2 * x], li = L[2 * x + 1];
                long xp = x + 1 == N ? 0 : x + 1, xm = x == 0 ? N - 1 : x - 1;
                Rn[2 * xp] = cr * rr - sn * li; Rn[2 * xp + 1] = cr * ri + sn * lr;
                Ln[2 * xm] = -sn * ri + cr * lr; Ln[2 * xm + 1] = sn * rr + cr * li;
            }
        }
        double *tmp = cur; cur = nxt; nxt = tmp;
    }
    if (cur != psi) memcpy(psi, cur, (size_t)4 * N * 16);
    free(buf);
}
