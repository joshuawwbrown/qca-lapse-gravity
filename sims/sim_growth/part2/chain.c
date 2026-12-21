/* chain.c -- a wave on a growing 1D chain of cells (periodic).  Each cell holds two numbers (s0, s1).
 *
 * Wave models (model=...):
 *   transport : s0 is a right-moving amplitude; each tick it moves exactly one cell to the right ("light at
 *               one hop per tick").  s1 is unused.
 *   schrod    : s0 + i s1 is a complex amplitude psi with nearest-neighbour hopping H psi[i] = -theta (psi[i+1] + psi[i-1]);
 *               each tick is one Crank-Nicolson step (1 + iH/2) psi' = (1 - iH/2) psi: unitary and the same for
 *               every cell.  (A brick-wall of even/odd bond gates was tried first and dropped: inserting a cell
 *               shifts the even/odd pattern of every cell to its right, which is not a local rule.)
 *   leapfrog  : second-order wave equation, s0 = field now, s1 = field one tick ago:
 *               new[i] = 2 s0[i] - s1[i] + c2 (s0[i+1] + s0[i-1] - 2 s0[i])   (c2 = 1: one hop per tick).
 * Growth: before each tick every cell splits with probability lambda.
 *   rule=copy  : both halves get the parent's state                       (the plan's rule)
 *   rule=share : both halves get the parent's state / sqrt(2)             (keeps sum |amplitude|^2)
 *   rule=lin   : the new cell, placed after its parent, gets the mean of its two neighbours
 * Usage: chain <init.bin> <outprefix> model=transport lambda=1e-3 ticks=2000 ncheck=8 rule=copy c2=1.0 theta=0.5 seed=1
 * init.bin: int64 M, double s0[M], double s1[M].  Checkpoints <outprefix>_<n>.bin: int64 tick, int64 M, s0, s1.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <complex.h>

static uint64_t rs[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rnd64(void) {
    uint64_t r = rotl(rs[1] * 5, 7) * 9, t = rs[1] << 17;
    rs[2] ^= rs[0]; rs[3] ^= rs[1]; rs[1] ^= rs[2]; rs[0] ^= rs[3]; rs[2] ^= t; rs[3] = rotl(rs[3], 45); return r;
}
static void seed_rng(uint64_t s) { for (int i = 0; i < 4; i++) { s += 0x9E3779B97F4A7C15ULL; uint64_t z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; rs[i] = z ^ (z >> 31); } }
static inline double rnd01(void) { return ((rnd64() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static void die(const char *s) { fprintf(stderr, "chain: %s\n", s); exit(1); }
static const char *arg(int argc, char **argv, const char *key, const char *def) {
    size_t l = strlen(key);
    for (int i = 3; i < argc; i++) if (!strncmp(argv[i], key, l) && argv[i][l] == '=') return argv[i] + l + 1;
    return def;
}
static void dump(const char *prefix, int n, int64_t tick, int64_t M, const double *u, const double *uo) {
    char fn[1024]; snprintf(fn, sizeof fn, "%s_%d.bin", prefix, n);
    FILE *f = fopen(fn, "wb"); if (!f) die("cannot write checkpoint");
    fwrite(&tick, 8, 1, f); fwrite(&M, 8, 1, f); fwrite(u, 8, M, f); fwrite(uo, 8, M, f); fclose(f);
}
/* One Crank-Nicolson step for H = -theta (shift + shift^-1) on a ring of M cells.
 * Solves the cyclic tridiagonal system (diagonal 1, off-diagonals e = -i theta/2) by Thomas + Sherman-Morrison. */
static double complex *cw, *cy, *cz, *cr; static int64_t ccap = 0;
static void cn_step(double *re, double *im, int64_t M, double theta) {
    if (M > ccap) { ccap = M * 2; cw = realloc(cw, (size_t)ccap * 16); cy = realloc(cy, (size_t)ccap * 16); cz = realloc(cz, (size_t)ccap * 16); cr = realloc(cr, (size_t)ccap * 16);
        if (!cw || !cy || !cz || !cr) die("out of memory"); }
    const double complex e = -0.5 * I * theta;
    for (int64_t i = 0; i < M; i++) { int64_t l = i ? i - 1 : M - 1, r = i + 1 < M ? i + 1 : 0;
        cr[i] = (re[i] + I * im[i]) - e * ((re[l] + I * im[l]) + (re[r] + I * im[r])); }      /* (1 - iH/2) psi */
    /* cyclic system A x = r with A = B + u v^T, u = (g,0,..,0,e), v = (1,0,..,0,e/g), g = -1 */
    const double complex g = -1.0, d0 = 1.0 - g, dl = 1.0 - e * e / g;
    cw[0] = e / d0; cy[0] = cr[0] / d0; cz[0] = g / d0;
    for (int64_t i = 1; i < M; i++) {
        double complex dd = (i == M - 1 ? dl : 1.0) - e * cw[i - 1];
        cw[i] = e / dd; cy[i] = (cr[i] - e * cy[i - 1]) / dd; cz[i] = ((i == M - 1 ? e : 0.0) - e * cz[i - 1]) / dd;
    }
    for (int64_t i = M - 2; i >= 0; i--) { cy[i] -= cw[i] * cy[i + 1]; cz[i] -= cw[i] * cz[i + 1]; }
    double complex fct = (cy[0] + e * cy[M - 1] / g) / (1.0 + cz[0] + e * cz[M - 1] / g);
    for (int64_t i = 0; i < M; i++) { double complex x = cy[i] - fct * cz[i]; re[i] = creal(x); im[i] = cimag(x); }
}
int main(int argc, char **argv) {
    if (argc < 3) die("usage: chain init.bin outprefix key=value ...");
    double lam = atof(arg(argc, argv, "lambda", "1e-3")), c2 = atof(arg(argc, argv, "c2", "1.0")), theta = atof(arg(argc, argv, "theta", "0.5"));
    int64_t ticks = atoll(arg(argc, argv, "ticks", "2000")); int ncheck = atoi(arg(argc, argv, "ncheck", "8"));
    const char *rule = arg(argc, argv, "rule", "copy"), *model = arg(argc, argv, "model", "transport");
    int lin = !strcmp(rule, "lin"); double fac = !strcmp(rule, "share") ? sqrt(0.5) : 1.0;
    int mdl = !strcmp(model, "transport") ? 0 : !strcmp(model, "schrod") ? 1 : !strcmp(model, "leapfrog") ? 2 : -1;
    if (mdl < 0) die("unknown model");
    seed_rng(strtoull(arg(argc, argv, "seed", "1"), 0, 10));
    FILE *f = fopen(argv[1], "rb"); if (!f) die("cannot open init"); int64_t M;
    if (fread(&M, 8, 1, f) != 1) die("bad init");
    int64_t cap = (int64_t)(M * exp(lam * ticks) * 1.3) + 1024;
    double *u = malloc((size_t)cap * 8), *uo = malloc((size_t)cap * 8), *a = malloc((size_t)cap * 8), *b = malloc((size_t)cap * 8);
    if (!u || !uo || !a || !b) die("out of memory");
    if (fread(u, 8, M, f) != (size_t)M || fread(uo, 8, M, f) != (size_t)M) die("short init");
    fclose(f);
    double lg = log1p(-lam);
    dump(argv[2], 0, 0, M, u, uo);
    for (int64_t t = 1; t <= ticks; t++) {
        if (lam > 0) {                                              /* splits: geometric gaps between splitting cells */
            int64_t src = 0, dst = 0, next = (int64_t)floor(log(rnd01()) / lg);
            while (next < M) {
                int64_t len = next + 1 - src;                       /* copy cells src..next, then insert one */
                if (dst + len + 1 > cap) die("chain grew beyond capacity");
                memcpy(a + dst, u + src, (size_t)len * 8); memcpy(b + dst, uo + src, (size_t)len * 8); dst += len;
                if (lin) { int64_t r = (next + 1) % M; a[dst] = 0.5 * (u[next] + u[r]); b[dst] = 0.5 * (uo[next] + uo[r]); }
                else { a[dst - 1] *= fac; b[dst - 1] *= fac; a[dst] = a[dst - 1]; b[dst] = b[dst - 1]; }
                dst++; src = next + 1; next += 1 + (int64_t)floor(log(rnd01()) / lg);
            }
            memcpy(a + dst, u + src, (size_t)(M - src) * 8); memcpy(b + dst, uo + src, (size_t)(M - src) * 8); dst += M - src;
            M = dst; double *s = u; u = a; a = s; s = uo; uo = b; b = s;
        }
        if (mdl == 0) {                                             /* one hop to the right */
            double last = u[M - 1]; memmove(u + 1, u, (size_t)(M - 1) * 8); u[0] = last;
        } else if (mdl == 1) {
            cn_step(u, uo, M, theta);
        } else {
            a[0] = 2 * u[0] - uo[0] + c2 * (u[1] + u[M - 1] - 2 * u[0]);
            for (int64_t i = 1; i < M - 1; i++) a[i] = 2 * u[i] - uo[i] + c2 * (u[i + 1] + u[i - 1] - 2 * u[i]);
            a[M - 1] = 2 * u[M - 1] - uo[M - 1] + c2 * (u[0] + u[M - 2] - 2 * u[M - 1]);
            double *s = uo; uo = u; u = a; a = s;
        }
        if (t % (ticks / ncheck) == 0) dump(argv[2], (int)(t / (ticks / ncheck)), t, M, u, uo);
    }
    return 0;
}
