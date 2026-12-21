/* walk5.c -- sim_edge5: density-matrix block of the two-amplitude walk with the record-averaged burn channel,
 * one fused pass per tick (same arithmetic as sim_edge4/item8/walk.c dm_evolve, checked against it in run_checks).
 *
 * rho: 4 blocks [a][b] of n x n complex (row x, column x'), a, b = 0 (R), 1 (L).
 * Per tick: rows mixed by U(x) = [[c, i s], [i s, c]], columns by conj(U(x')), theta(x) = theta0 (1 + g (x - xc));
 *           then R hops +1 and L hops -1 on each index.
 * Burn: the block is multiplied by F[(x - x') mod n] (F real) on the ticks t with (t + phase) % every == 0;
 *   order 0: after the hop, on the new positions (sim_edge4 rule);  order 1: before the mix, on the old positions.
 * The mix is local, so "between mix and hop" is identical to order 1.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

void dm_evolve5(double *rho, long n, long nticks, double theta0, double g, double xc, const double *F, int order,
                long every, long phase, long t0) {
    double *c = malloc(n * 8), *s = malloc(n * 8);
    size_t blk = (size_t)n * n * 2;
    double *buf = malloc(4 * blk * 8);
    double *Fx = malloc((2 * n + 8) * 8), *One = malloc((2 * n + 8) * 8);      /* Fx[k] = F[(k - n - 2) mod n] */
    for (long k = 0; k < 2 * n + 8; k++) { long d = ((k - n - 2) % n + n) % n; Fx[k] = F ? F[d] : 1.0; One[k] = 1.0; }
    for (long x = 0; x < n; x++) { double th = theta0 * (1.0 + g * ((double)x - xc)); c[x] = cos(th); s[x] = sin(th); }
    double *cur = rho, *nxt = buf;
    if (every < 1) every = 1;
    for (long t = 0; t < nticks; t++) {
        int burn = F && ((t0 + t + phase) % every == 0);
        const double *W = burn ? Fx : One;
        #pragma omp parallel for schedule(static)
        for (long x = 0; x < n; x++) {
            const double cx = c[x], sx = s[x];
            const long xp = x + 1 == n ? 0 : x + 1, xm = x == 0 ? n - 1 : x - 1;
            const double *sRR = cur + 0 * blk + (size_t)x * n * 2, *sRL = cur + 1 * blk + (size_t)x * n * 2;
            const double *sLR = cur + 2 * blk + (size_t)x * n * 2, *sLL = cur + 3 * blk + (size_t)x * n * 2;
            double *dRR = nxt + 0 * blk + (size_t)xp * n * 2, *dRL = nxt + 1 * blk + (size_t)xp * n * 2;
            double *dLR = nxt + 2 * blk + (size_t)xm * n * 2, *dLL = nxt + 3 * blk + (size_t)xm * n * 2;
            const double *w0 = W + (x + n + 2);                 /* w0[-y] = F[x - y] */
            for (long y = 0; y < n; y++) {
                const double cy = c[y], sy = s[y];
                const long yp = y + 1 == n ? 0 : y + 1, ym = y == 0 ? n - 1 : y - 1;
                double a_r = sRR[2 * y], a_i = sRR[2 * y + 1], b_r = sRL[2 * y], b_i = sRL[2 * y + 1];
                double e_r = sLR[2 * y], e_i = sLR[2 * y + 1], f_r = sLL[2 * y], f_i = sLL[2 * y + 1];
                /* rows: R' = c R + i s L, L' = i s R + c L (for column index R: a,e; column index L: b,f) */
                double tRR_r = cx * a_r - sx * e_i, tRR_i = cx * a_i + sx * e_r;
                double tLR_r = -sx * a_i + cx * e_r, tLR_i = sx * a_r + cx * e_i;
                double tRL_r = cx * b_r - sx * f_i, tRL_i = cx * b_i + sx * f_r;
                double tLL_r = -sx * b_i + cx * f_r, tLL_i = sx * b_r + cx * f_i;
                /* columns: R' = c R - i s L, L' = -i s R + c L */
                double mRR_r = cy * tRR_r + sy * tRL_i, mRR_i = cy * tRR_i - sy * tRL_r;
                double mRL_r = sy * tRR_i + cy * tRL_r, mRL_i = -sy * tRR_r + cy * tRL_i;
                double mLR_r = cy * tLR_r + sy * tLL_i, mLR_i = cy * tLR_i - sy * tLL_r;
                double mLL_r = sy * tLR_i + cy * tLL_r, mLL_i = -sy * tLR_r + cy * tLL_i;
                double wRR, wRL, wLR, wLL;
                if (order == 0) { wRR = w0[-y]; wLL = wRR; wRL = w0[-y + 2]; wLR = w0[-y - 2]; }
                else { wRR = wRL = wLR = wLL = w0[-y]; }
                dRR[2 * yp] = wRR * mRR_r; dRR[2 * yp + 1] = wRR * mRR_i;
                dRL[2 * ym] = wRL * mRL_r; dRL[2 * ym + 1] = wRL * mRL_i;
                dLR[2 * yp] = wLR * mLR_r; dLR[2 * yp + 1] = wLR * mLR_i;
                dLL[2 * ym] = wLL * mLL_r; dLL[2 * ym + 1] = wLL * mLL_i;
            }
        }
        double *tmp = cur; cur = nxt; nxt = tmp;
    }
    if (cur != rho) memcpy(rho, cur, 4 * blk * 8);
    free(c); free(s); free(buf); free(Fx); free(One);
}
