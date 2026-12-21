/* gsplit.c -- coordinate-free edge-split growth on a plain graph (the critique's rules G2 and G2e).
 *
 * G2 : a cell v is chosen, then a random neighbour w.  C = common neighbours of v and w.  A new cell x is
 *      linked to v, w and every cell of C; the link v-w is removed.
 * G2e: G2, then a local degree cap: while a neighbour u of x has more than `cap` links it drops the link
 *      u-y with the fewest common neighbours (at least 3, and y must keep more than 6 links).
 * Usage: gsplit <graph> <regions.bin> <landmarks> <outprefix> mode=poisson|gen cap=0 nfinal=1280000 seed=12
 * Output: <outprefix>_<j>.vg and .lm at every doubling, one JSON line per snapshot on stdout.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

typedef struct { int *a; int len, cap; } Adj;
static Adj *A; static int nV, nVcap; static int *mark; static int stamp = 0; static int *reg; static long *regcount, *regcount0; static int nreg;
static uint64_t rs[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rnd64(void) {
    uint64_t r = rotl(rs[1] * 5, 7) * 9, t = rs[1] << 17;
    rs[2] ^= rs[0]; rs[3] ^= rs[1]; rs[1] ^= rs[2]; rs[0] ^= rs[3]; rs[2] ^= t; rs[3] = rotl(rs[3], 45); return r;
}
static void seed_rng(uint64_t s) { for (int i = 0; i < 4; i++) { s += 0x9E3779B97F4A7C15ULL; uint64_t z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; rs[i] = z ^ (z >> 31); } }
static inline int rndint(int k) { return (int)(((rnd64() >> 32) * (uint64_t)k) >> 32); }
static void die(const char *s) { fprintf(stderr, "gsplit: %s\n", s); exit(1); }
static const char *arg(int argc, char **argv, const char *key, const char *def) {
    size_t l = strlen(key);
    for (int i = 5; i < argc; i++) if (!strncmp(argv[i], key, l) && argv[i][l] == '=') return argv[i] + l + 1;
    return def;
}
static inline void addhalf(int u, int w) {
    Adj *p = &A[u];
    if (p->len == p->cap) { p->cap = p->cap * 2 + 8; p->a = realloc(p->a, (size_t)p->cap * 4); if (!p->a) die("out of memory"); }
    p->a[p->len++] = w;
}
static inline void delhalf(int u, int w) {
    Adj *p = &A[u];
    for (int i = 0; i < p->len; i++) if (p->a[i] == w) { p->a[i] = p->a[--p->len]; return; }
    die("delhalf: link not found");
}
static int ncommon(int u, int y) {       /* neighbours of u must already carry mark == stamp */
    int c = 0; for (int i = 0; i < A[y].len; i++) c += (mark[A[y].a[i]] == stamp); return c;
}
static long ndrop = 0;
static void split(int v, int cap) {
    if (A[v].len == 0) return;
    int w = A[v].a[rndint(A[v].len)], x = nV++;
    if (nV > nVcap) die("capacity exceeded");
    A[x].a = NULL; A[x].len = A[x].cap = 0; reg[x] = reg[v]; regcount[reg[x]]++;
    stamp++; for (int i = 0; i < A[v].len; i++) mark[A[v].a[i]] = stamp;
    for (int i = 0; i < A[w].len; i++) { int c = A[w].a[i]; if (mark[c] == stamp) { addhalf(x, c); } }
    for (int i = 0; i < A[x].len; i++) addhalf(A[x].a[i], x);
    delhalf(v, w); delhalf(w, v);
    addhalf(x, v); addhalf(v, x); addhalf(x, w); addhalf(w, x);
    if (cap > 0) {
        int nx = A[x].len; int *nb = malloc((size_t)nx * 4); memcpy(nb, A[x].a, (size_t)nx * 4);
        for (int i = 0; i < nx; i++) {
            int u = nb[i];
            while (A[u].len > cap) {
                stamp++; for (int k = 0; k < A[u].len; k++) mark[A[u].a[k]] = stamp;
                int best = -1, bs = 99;
                for (int k = 0; k < A[u].len; k++) { int y = A[u].a[k]; if (A[y].len <= 6) continue; int s = ncommon(u, y); if (s >= 3 && s < bs) { best = y; bs = s; } }
                if (best < 0) break;
                delhalf(u, best); delhalf(best, u); ndrop++;
            }
        }
        free(nb);
    }
}
static void write_snapshot(const char *prefix, int j, int *lm, int nlm, double secs) {
    char fn[1024]; int64_t n = nV, m = 0; for (int i = 0; i < nV; i++) m += A[i].len;
    snprintf(fn, sizeof fn, "%s_%d.vg", prefix, j); FILE *f = fopen(fn, "wb"); if (!f) die("cannot write snapshot");
    fwrite(&n, 8, 1, f); fwrite(&m, 8, 1, f); int64_t o = 0; fwrite(&o, 8, 1, f);
    for (int i = 0; i < nV; i++) { o += A[i].len; fwrite(&o, 8, 1, f); }
    for (int i = 0; i < nV; i++) fwrite(A[i].a, 4, A[i].len, f);
    fclose(f);
    snprintf(fn, sizeof fn, "%s_%d.lm", prefix, j); f = fopen(fn, "wb"); fwrite(&nlm, 4, 1, f); fwrite(lm, 4, nlm, f); fclose(f);
    double rm = 0, r2 = 0, inv = 0;
    for (int r = 0; r < nreg; r++) { double g = (double)regcount[r] / regcount0[r]; rm += g; r2 += g * g; inv += 1.0 / regcount0[r]; }
    rm /= nreg; r2 = r2 / nreg - rm * rm; inv /= nreg;
    printf("{\"j\": %d, \"N\": %d, \"links\": %lld, \"dropped_links\": %ld, \"region_growth_mean\": %.4f, \"region_growth_cv\": %.4f, \"region_inv_n0\": %.5f, \"secs\": %.1f}\n",
           j, nV, (long long)(m / 2), ndrop, rm, sqrt(r2 > 0 ? r2 : 0) / rm, inv, secs);
    fflush(stdout);
}
int main(int argc, char **argv) {
    if (argc < 5) die("usage: gsplit graph regions landmarks outprefix key=value ...");
    const char *mode = arg(argc, argv, "mode", "poisson");
    int cap = atoi(arg(argc, argv, "cap", "0")), nfinal = atoi(arg(argc, argv, "nfinal", "1280000"));
    seed_rng(strtoull(arg(argc, argv, "seed", "12"), 0, 10));
    clock_t c0 = clock();
    FILE *f = fopen(argv[1], "rb"); if (!f) die("cannot open graph"); int64_t n, m;
    if (fread(&n, 8, 1, f) != 1 || fread(&m, 8, 1, f) != 1) die("bad graph header");
    int64_t *off = malloc((size_t)(n + 1) * 8); int32_t *adj = malloc((size_t)m * 4);
    if (fread(off, 8, n + 1, f) != (size_t)(n + 1) || fread(adj, 4, m, f) != (size_t)m) die("short graph file");
    fclose(f);
    nVcap = nfinal * 2 + 16; A = calloc(nVcap, sizeof(Adj)); mark = calloc(nVcap, 4); reg = malloc((size_t)nVcap * 4);
    if (!A || !mark || !reg) die("out of memory");
    nV = (int)n; for (int i = 0; i < nV; i++) for (int64_t e = off[i]; e < off[i + 1]; e++) addhalf(i, adj[e]);
    free(off); free(adj);
    f = fopen(argv[2], "rb"); if (!f) die("cannot open regions"); int32_t nr; if (fread(&nr, 4, 1, f) != 1) die("bad regions"); nreg = nr;
    if (fread(reg, 4, nV, f) != (size_t)nV) die("short regions file");
    fclose(f);
    regcount = calloc(nreg, sizeof(long)); regcount0 = malloc(nreg * sizeof(long));
    for (int i = 0; i < nV; i++) regcount[reg[i]]++;
    memcpy(regcount0, regcount, nreg * sizeof(long));
    int32_t nlm; f = fopen(argv[3], "rb"); if (!f) die("cannot open landmarks"); if (fread(&nlm, 4, 1, f) != 1) die("bad landmarks");
    int *lm = malloc((size_t)nlm * 4); if (fread(lm, 4, nlm, f) != (size_t)nlm) die("short landmark file");
    fclose(f);
    int j = 0; write_snapshot(argv[4], 0, lm, nlm, 0.0); long target = 2L * nV;
    if (!strcmp(mode, "gen")) {
        int *order = malloc((size_t)nVcap * 4);
        while (nV < nfinal) {
            int k = nV; for (int i = 0; i < k; i++) order[i] = i;
            for (int i = k - 1; i > 0; i--) { int r = rndint(i + 1), s = order[i]; order[i] = order[r]; order[r] = s; }
            for (int i = 0; i < k; i++) split(order[i], cap);
            j++; write_snapshot(argv[4], j, lm, nlm, (double)(clock() - c0) / CLOCKS_PER_SEC);
        }
    } else {
        while (nV < nfinal) {
            split(rndint(nV), cap);
            if (nV >= target) { j++; write_snapshot(argv[4], j, lm, nlm, (double)(clock() - c0) / CLOCKS_PER_SEC); target *= 2; }
        }
    }
    return 0;
}
