/* walk.c -- item 8 hot loops (Plan G).  Built as a shared library, called from run8.py through ctypes.
 *
 * evolve():    1D two-amplitude walk for two internal states at once.  Per tick: mix (R, L) in each cell by
 *              [[cos th, i sin th], [i sin th, cos th]], then R hops right and L hops left (ring of N cells).
 *              How the clock rate f(x) = 1 + g (x - xc) enters is the "mode":
 *                0 (a)  fractional gate: th = theta0 f(x), every tick
 *                1 (b)  whole ticks, merge: a cell ticks when its accumulator acc += f(x)/fmax passes 1; then it mixes by
 *                       theta0 fmax and hops out; otherwise its amplitudes stay and arrivals are ADDED to them
 *                2 (b2) whole ticks, unitary: hops every tick; the mixing step is done only on the cell's ticks
 *                3 (c)  random funding: hops every tick; the mixing step is done with probability f(x)/fmax
 *              Both internal states see the same cells, so they share tick decisions.
 * dm_evolve(): exact density-matrix block rho12[(a,x),(b,x')] (a, b = R, L) under the same walk (mode 0) with the
 *              record-averaged burn channel: every tick the block is multiplied by F[(x - x') mod n].
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rs[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rnd64(void) {
    uint64_t r = rs[0] + rs[3], t = rs[1] << 17;
    rs[2] ^= rs[0]; rs[3] ^= rs[1]; rs[1] ^= rs[2]; rs[0] ^= rs[3]; rs[2] ^= t; rs[3] = rotl(rs[3], 45);
    return r;
}
static void seed_rng(uint64_t s) {
    for (int i = 0; i < 4; i++) { s += 0x9E3779B97F4A7C15ULL; uint64_t z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; rs[i] = z ^ (z >> 31); }
}

/* psi: 4 arrays of N complex numbers (re, im interleaved): [state 0: R, L][state 1: R, L].
 * acc: per-cell clock accumulators in [0,1) (modes 1, 2; updated in place so a run can be continued).
 * normlog: norm^2 (both states) every log_every ticks, at most nlog entries.  Returns the number of entries written. */
long evolve(double *psi, long N, long nticks, int mode, double theta0, double g, double xc, double *acc, uint64_t seed,
            double *normlog, long log_every, long nlog) {
    double *c = malloc(N * 8), *s = malloc(N * 8), *f = malloc(N * 8);
    double *buf = malloc((size_t)4 * N * 16);
    uint8_t *tick = malloc(N);
    double fmax = 1.0 + g * ((g > 0 ? (double)(N - 1) : 0.0) - xc);
    for (long x = 0; x < N; x++) {
        double fx = 1.0 + g * ((double)x - xc);
        f[x] = fx / fmax;
        double th = mode == 0 ? theta0 * fx : theta0 * fmax;
        c[x] = cos(th); s[x] = sin(th);
    }
    seed_rng(seed);
    long nw = 0;
    double *cur = psi, *nxt = buf;
    for (long t = 0; t < nticks; t++) {
        if (mode == 1 || mode == 2) {
            for (long x = 0; x < N; x++) { double a = acc[x] + f[x]; if (a >= 1.0) { a -= 1.0; tick[x] = 1; } else tick[x] = 0; acc[x] = a; }
        } else if (mode == 3) {
            for (long x = 0; x < N; x++) tick[x] = ((double)(rnd64() >> 11) * (1.0 / 9007199254740992.0)) < f[x];
        }
        for (int st = 0; st < 2; st++) {
            const double *R = cur + (size_t)(2 * st) * 2 * N, *L = cur + (size_t)(2 * st + 1) * 2 * N;
            double *Rn = nxt + (size_t)(2 * st) * 2 * N, *Ln = nxt + (size_t)(2 * st + 1) * 2 * N;
            if (mode == 0) {
                for (long x = 0; x < N; x++) {
                    double cr = c[x], sn = s[x], rr = R[2 * x], ri = R[2 * x + 1], lr = L[2 * x], li = L[2 * x + 1];
                    long xp = x + 1 == N ? 0 : x + 1, xm = x == 0 ? N - 1 : x - 1;
                    Rn[2 * xp] = cr * rr - sn * li; Rn[2 * xp + 1] = cr * ri + sn * lr;
                    Ln[2 * xm] = -sn * ri + cr * lr; Ln[2 * xm + 1] = sn * rr + cr * li;
                }
            } else if (mode == 1) {
                memset(Rn, 0, (size_t)2 * N * 8); memset(Ln, 0, (size_t)2 * N * 8);
                for (long x = 0; x < N; x++) {
                    double rr = R[2 * x], ri = R[2 * x + 1], lr = L[2 * x], li = L[2 * x + 1];
                    if (tick[x]) {
                        double cr = c[x], sn = s[x];
                        long xp = x + 1 == N ? 0 : x + 1, xm = x == 0 ? N - 1 : x - 1;
                        Rn[2 * xp] += cr * rr - sn * li; Rn[2 * xp + 1] += cr * ri + sn * lr;
                        Ln[2 * xm] += -sn * ri + cr * lr; Ln[2 * xm + 1] += sn * rr + cr * li;
                    } else { Rn[2 * x] += rr; Rn[2 * x + 1] += ri; Ln[2 * x] += lr; Ln[2 * x + 1] += li; }
                }
            } else {
                for (long x = 0; x < N; x++) {
                    double cr = tick[x] ? c[x] : 1.0, sn = tick[x] ? s[x] : 0.0, rr = R[2 * x], ri = R[2 * x + 1], lr = L[2 * x], li = L[2 * x + 1];
                    long xp = x + 1 == N ? 0 : x + 1, xm = x == 0 ? N - 1 : x - 1;
                    Rn[2 * xp] = cr * rr - sn * li; Rn[2 * xp + 1] = cr * ri + sn * lr;
                    Ln[2 * xm] = -sn * ri + cr * lr; Ln[2 * xm + 1] = sn * rr + cr * li;
                }
            }
        }
        double *tmp = cur; cur = nxt; nxt = tmp;
        if (normlog && log_every > 0 && (t + 1) % log_every == 0 && nw < nlog) {
            double n2 = 0; for (long i = 0; i < 8 * N; i++) n2 += cur[i] * cur[i];
            normlog[nw++] = n2;
        }
    }
    if (cur != psi) memcpy(psi, cur, (size_t)4 * N * 16);
    free(c); free(s); free(f); free(buf); free(tick);
    return nw;
}

/* rho: 4 blocks [a][b] of n x n complex (row x, column x'), a, b = 0 (R), 1 (L).  F: n real factors by (x - x') mod n,
 * or NULL for no burns.  theta(x) = theta0 (1 + g (x - xc)). */
void dm_evolve(double *rho, long n, long nticks, double theta0, double g, double xc, const double *F) {
    double *c = malloc(n * 8), *s = malloc(n * 8);
    size_t blk = (size_t)n * n * 2;
    double *buf = malloc(4 * blk * 8);
    for (long x = 0; x < n; x++) { double th = theta0 * (1.0 + g * ((double)x - xc)); c[x] = cos(th); s[x] = sin(th); }
    double *cur = rho, *nxt = buf;
    for (long t = 0; t < nticks; t++) {
        /* rows: (R, L) <- U (R, L) with the row cell's angle */
        for (int b = 0; b < 2; b++) {
            double *PR = cur + (size_t)(0 * 2 + b) * blk, *PL = cur + (size_t)(1 * 2 + b) * blk;
            for (long x = 0; x < n; x++) {
                double cr = c[x], sn = s[x]; double *r = PR + (size_t)x * n * 2, *l = PL + (size_t)x * n * 2;
                for (long y = 0; y < n; y++) {
                    double rr = r[2 * y], ri = r[2 * y + 1], lr = l[2 * y], li = l[2 * y + 1];
                    r[2 * y] = cr * rr - sn * li; r[2 * y + 1] = cr * ri + sn * lr;
                    l[2 * y] = -sn * ri + cr * lr; l[2 * y + 1] = sn * rr + cr * li;
                }
            }
        }
        /* columns: (R, L) <- conj(U) (R, L) with the column cell's angle */
        for (int a = 0; a < 2; a++) {
            double *PR = cur + (size_t)(a * 2 + 0) * blk, *PL = cur + (size_t)(a * 2 + 1) * blk;
            for (long x = 0; x < n; x++) {
                double *r = PR + (size_t)x * n * 2, *l = PL + (size_t)x * n * 2;
                for (long y = 0; y < n; y++) {
                    double cr = c[y], sn = s[y], rr = r[2 * y], ri = r[2 * y + 1], lr = l[2 * y], li = l[2 * y + 1];
                    r[2 * y] = cr * rr + sn * li; r[2 * y + 1] = cr * ri - sn * lr;
                    l[2 * y] = sn * ri + cr * lr; l[2 * y + 1] = -sn * rr + cr * li;
                }
            }
        }
        /* hops on both indices, and the burn factor of the new positions */
        for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) {
            const double *src = cur + (size_t)(a * 2 + b) * blk; double *dst = nxt + (size_t)(a * 2 + b) * blk;
            long da = a == 0 ? 1 : -1, db = b == 0 ? 1 : -1;
            for (long x = 0; x < n; x++) {
                long xn = (x + da + n) % n; const double *sr = src + (size_t)x * n * 2; double *dr = dst + (size_t)xn * n * 2;
                for (long y = 0; y < n; y++) {
                    long yn = y + db; if (yn < 0) yn += n; else if (yn >= n) yn -= n;
                    double w = 1.0;
                    if (F) { long d = xn - yn; if (d < 0) d += n; w = F[d]; }
                    dr[2 * yn] = w * sr[2 * y]; dr[2 * yn + 1] = w * sr[2 * y + 1];
                }
            }
        }
        double *tmp = cur; cur = nxt; nxt = tmp;
    }
    if (cur != rho) memcpy(rho, cur, 4 * blk * 8);
    free(c); free(s); free(buf);
}
