/* measure.c -- coordinate-free measurements on a cell graph.  All distances are hop counts.
 *
 * Usage: measure <graph> <landmarks> seed=7 balls=48 edges=20000 spectral=1 probes=0(auto) smax=64
 * Prints one JSON object:
 *   degree statistics, number of connected components,
 *   tetrad distances (6 per landmark tetrad),
 *   ball growth: mean and variance over random centres of V(r) = number of cells within r hops,
 *   return probability P(t) of the lazy random walk, t = 1..2*smax (stochastic trace estimate),
 *   detour histograms D1 (edge deleted) and D2 (edge and common neighbours of its ends deleted;
 *   bin 0 = D2 undefined because one end has no other neighbour, bin 11 = not reached within the cap).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

static int64_t n, m, *off; static int32_t *adj;
static uint64_t rs[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rnd64(void) {
    uint64_t r = rotl(rs[1] * 5, 7) * 9, t = rs[1] << 17;
    rs[2] ^= rs[0]; rs[3] ^= rs[1]; rs[1] ^= rs[2]; rs[0] ^= rs[3]; rs[2] ^= t; rs[3] = rotl(rs[3], 45); return r;
}
static void seed_rng(uint64_t s) { for (int i = 0; i < 4; i++) { s += 0x9E3779B97F4A7C15ULL; uint64_t z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; rs[i] = z ^ (z >> 31); } }
static inline int64_t rndint(int64_t k) { return (int64_t)(((__uint128_t)rnd64() * (uint64_t)k) >> 64); }
static void die(const char *s) { fprintf(stderr, "measure: %s\n", s); exit(1); }
static const char *arg(int argc, char **argv, const char *key, const char *def) {
    size_t l = strlen(key);
    for (int i = 3; i < argc; i++) if (!strncmp(argv[i], key, l) && argv[i][l] == '=') return argv[i] + l + 1;
    return def;
}

static int32_t *dist, *queue;
/* full BFS from s; returns number reached; cnt[r] += cells at distance r (if cnt), up to rcap */
static int64_t bfs(int32_t s, int64_t *cnt, int rcap, int *ecc) {
    memset(dist, 0xff, (size_t)n * 4);
    int64_t head = 0, tail = 0; dist[s] = 0; queue[tail++] = s; int maxd = 0;
    while (head < tail) {
        int32_t u = queue[head++]; int d = dist[u]; if (d > maxd) maxd = d;
        if (cnt && d < rcap) cnt[d]++;
        for (int64_t e = off[u]; e < off[u + 1]; e++) { int32_t w = adj[e]; if (dist[w] < 0) { dist[w] = d + 1; queue[tail++] = w; } }
    }
    if (ecc) *ecc = maxd;
    return tail;
}

/* detour from u to v avoiding the direct edge and every cell with blk[] == stamp; depth and size capped */
static int32_t *blk, *seen; static int32_t stampc = 0;
static int detour(int32_t u, int32_t v, int depthcap, int64_t sizecap) {
    stampc++; int64_t head = 0, tail = 0; seen[u] = stampc; dist[u] = 0; queue[tail++] = u;
    while (head < tail) {
        int32_t x = queue[head++]; int d = dist[x]; if (d >= depthcap) break;
        for (int64_t e = off[x]; e < off[x + 1]; e++) {
            int32_t w = adj[e];
            if (x == u && w == v) continue;
            if (w == v) return d + 1;
            if (seen[w] == stampc || blk[w] == stampc) continue;
            seen[w] = stampc; dist[w] = d + 1; queue[tail++] = w;
            if (tail > sizecap) return depthcap + 1;
        }
    }
    return depthcap + 1;
}

int main(int argc, char **argv) {
    if (argc < 3) die("usage: measure graph landmarks [key=value ...]");
    FILE *f = fopen(argv[1], "rb"); if (!f) die("cannot open graph");
    if (fread(&n, 8, 1, f) != 1 || fread(&m, 8, 1, f) != 1) die("bad graph header");
    off = malloc((size_t)(n + 1) * 8); adj = malloc((size_t)m * 4);
    if (!off || !adj || fread(off, 8, n + 1, f) != (size_t)(n + 1) || fread(adj, 4, m, f) != (size_t)m) die("short graph file");
    fclose(f);
    int32_t nlm = 0, *lm = NULL;
    f = fopen(argv[2], "rb"); if (!f) die("cannot open landmarks");
    if (fread(&nlm, 4, 1, f) != 1) die("bad landmark file");
    lm = malloc((size_t)nlm * 4); if (fread(lm, 4, nlm, f) != (size_t)nlm) die("short landmark file");
    fclose(f);
    /* relabel cells in breadth-first order: neighbours get nearby indices, which makes every later pass cache-friendly */
    { int32_t *newid = malloc((size_t)n * 4), *order = malloc((size_t)n * 4); memset(newid, 0xff, (size_t)n * 4); int64_t tail = 0, head = 0;
      for (int64_t s = 0; s < n; s++) if (newid[s] < 0) { newid[s] = (int32_t)tail; order[tail++] = (int32_t)s;
          while (head < tail) { int32_t u = order[head++]; for (int64_t e = off[u]; e < off[u + 1]; e++) if (newid[adj[e]] < 0) { newid[adj[e]] = (int32_t)tail; order[tail++] = adj[e]; } } }
      int64_t *off2 = malloc((size_t)(n + 1) * 8); int32_t *adj2 = malloc((size_t)m * 4); if (!off2 || !adj2) die("out of memory");
      off2[0] = 0; for (int64_t i = 0; i < n; i++) { int32_t u = order[i]; int64_t k = off2[i]; for (int64_t e = off[u]; e < off[u + 1]; e++) adj2[k++] = newid[adj[e]]; off2[i + 1] = k; }
      for (int i = 0; i < nlm; i++) lm[i] = newid[lm[i]];
      free(off); free(adj); free(newid); free(order); off = off2; adj = adj2; }
    seed_rng(strtoull(arg(argc, argv, "seed", "7"), 0, 10));
    int nballs = atoi(arg(argc, argv, "balls", "48")), nedges = atoi(arg(argc, argv, "edges", "20000")), spectral = atoi(arg(argc, argv, "spectral", "1"));
    int probes = atoi(arg(argc, argv, "probes", "0")), smax = atoi(arg(argc, argv, "smax", "64"));
    dist = malloc((size_t)n * 4); queue = malloc((size_t)n * 4); blk = calloc(n, 4); seen = calloc(n, 4);
    if (!dist || !queue || !blk || !seen) die("out of memory");

    /* degrees */
    double s1 = 0, s2 = 0; int64_t dmax = 0; int64_t dh[41] = {0};
    for (int64_t i = 0; i < n; i++) { int64_t d = off[i + 1] - off[i]; s1 += d; s2 += (double)d * d; if (d > dmax) dmax = d; dh[d < 40 ? d : 40]++; }
    double dm = s1 / n, dsd = sqrt(s2 / n - dm * dm);
    printf("{\"N\": %lld, \"deg_mean\": %.4f, \"deg_sd\": %.4f, \"deg_max\": %lld, \"deg_hist_0to40plus\": [", (long long)n, dm, dsd, (long long)dmax);
    for (int i = 0; i <= 40; i++) printf("%lld%s", (long long)dh[i], i < 40 ? ", " : "]");

    /* components (size of the one containing cell 0, and count) */
    { int64_t ncomp = 0, big = 0; uint8_t *vis = calloc(n, 1);
      for (int64_t s = 0; s < n; s++) if (!vis[s]) { ncomp++; int64_t head = 0, tail = 0; vis[s] = 1; queue[tail++] = (int32_t)s;
          while (head < tail) { int32_t u = queue[head++]; for (int64_t e = off[u]; e < off[u + 1]; e++) if (!vis[adj[e]]) { vis[adj[e]] = 1; queue[tail++] = adj[e]; } }
          if (tail > big) big = tail; }
      free(vis); printf(", \"components\": %lld, \"largest_component\": %lld", (long long)ncomp, (long long)big); }

    /* landmark tetrads: 6 hop distances each (-1 = not connected) */
    printf(", \"tetrad_dist\": [");
    for (int t = 0; t + 3 < nlm; t += 4) {
        int d[6], k = 0;
        for (int a = 0; a < 3; a++) { bfs(lm[t + a], NULL, 0, NULL); for (int b = a + 1; b < 4; b++) d[k++] = dist[lm[t + b]]; }
        printf("%s[%d, %d, %d, %d, %d, %d]", t ? ", " : "", d[0], d[1], d[2], d[3], d[4], d[5]);
    }
    printf("]");

    /* ball growth from random centres */
    if (nballs > 0) { enum { RC = 4096 }; int64_t *cnt = malloc(RC * 8); double *vs = calloc(RC, 8), *vs2 = calloc(RC, 8); double esum = 0; int rtop = 0;
      for (int c = 0; c < nballs; c++) {
          memset(cnt, 0, RC * 8); int ecc; bfs((int32_t)rndint(n), cnt, RC, &ecc); esum += ecc; if (ecc > rtop) rtop = ecc;
          double v = 0; for (int r = 0; r < RC; r++) { v += cnt[r]; vs[r] += v; vs2[r] += v * v; }
      }
      if (rtop >= RC) rtop = RC - 1;
      printf(", \"ecc_mean\": %.2f, \"ball_mean\": [", esum / nballs);
      for (int r = 0; r <= rtop; r++) printf("%.2f%s", vs[r] / nballs, r < rtop ? ", " : "]");
      printf(", \"ball_cv\": [");
      for (int r = 0; r <= rtop; r++) { double mu = vs[r] / nballs, var = vs2[r] / nballs - mu * mu; printf("%.4f%s", sqrt(var > 0 ? var : 0) / mu, r < rtop ? ", " : "]"); }
      free(cnt); free(vs); free(vs2); }

    /* lazy-walk return probability by stochastic trace: P(2s) = |L^s z|^2 / n, P(2s+1) = (L^s z).(L^(s+1) z) / n */
    if (spectral) {
        if (probes <= 0) { probes = (int)ceil(4.0 * 1280000.0 / n); if (probes < 4) probes = 4; }
        double *x = malloc((size_t)n * 8), *y = malloc((size_t)n * 8), *isd = malloc((size_t)n * 8);
        double *P = calloc(2 * smax + 2, 8), *P2 = calloc(2 * smax + 2, 8);
        for (int64_t i = 0; i < n; i++) { int64_t d = off[i + 1] - off[i]; isd[i] = d ? 1.0 / sqrt((double)d) : 0; }
        for (int p = 0; p < probes; p++) {
            for (int64_t i = 0; i < n; i++) x[i] = (rnd64() >> 63) ? 1.0 : -1.0;
            for (int s = 0; s <= smax; s++) {
                double nn = 0, xy = 0;
                for (int64_t i = 0; i < n; i++) { double a = 0; for (int64_t e = off[i]; e < off[i + 1]; e++) a += isd[adj[e]] * x[adj[e]]; y[i] = 0.5 * x[i] + 0.5 * isd[i] * a; nn += x[i] * x[i]; xy += x[i] * y[i]; }
                P[2 * s] += nn / n; P2[2 * s] += nn / n * nn / n; P[2 * s + 1] += xy / n; P2[2 * s + 1] += xy / n * xy / n;
                double *t = x; x = y; y = t;
            }
        }
        printf(", \"probes\": %d, \"return_prob\": [", probes);
        for (int t = 0; t <= 2 * smax; t++) printf("%.6e%s", P[t] / probes, t < 2 * smax ? ", " : "]");
        printf(", \"return_prob_se\": [");
        for (int t = 0; t <= 2 * smax; t++) { double mu = P[t] / probes, var = P2[t] / probes - mu * mu; printf("%.3e%s", sqrt((var > 0 ? var : 0) / probes), t < 2 * smax ? ", " : "]"); }
        free(x); free(y); free(isd); free(P); free(P2);
    }

    /* detours */
    if (nedges > 0) {
        enum { DC = 10 }; int64_t h1[DC + 2] = {0}, h2[DC + 2] = {0};
        for (int k = 0; k < nedges; k++) {
            int64_t e = rndint(m); int64_t lo = 0, hi = n;                 /* source cell of directed entry e */
            while (hi - lo > 1) { int64_t mid = (lo + hi) / 2; if (off[mid] <= e) lo = mid; else hi = mid; }
            int32_t u = (int32_t)lo, v = adj[e];
            stampc++; int d1 = detour(u, v, DC, 200000); h1[d1]++;         /* blk[] carries an older stamp: nothing blocked */
            stampc++; int32_t st = stampc + 1;                              /* detour() will increment stampc to st */
            for (int64_t a = off[u]; a < off[u + 1]; a++) seen[adj[a]] = -st;   /* temporary mark of u's neighbours */
            for (int64_t b = off[v]; b < off[v + 1]; b++) if (seen[adj[b]] == -st) blk[adj[b]] = st;
            /* D2 is undefined if an end has no neighbour left outside the ring: counted in bin 0 ("enclosed"), not as long */
            int freeu = 0, freev = 0;
            for (int64_t q = off[u]; q < off[u + 1]; q++) if (adj[q] != v && blk[adj[q]] != st) { freeu = 1; break; }
            for (int64_t q = off[v]; q < off[v + 1]; q++) if (adj[q] != u && blk[adj[q]] != st) { freev = 1; break; }
            if (!freeu || !freev) { h2[0]++; stampc++; continue; }
            int d2 = detour(u, v, DC, 200000); h2[d2]++;
        }
        printf(", \"detour_edge_hist_0to11\": ["); for (int i = 0; i <= DC + 1; i++) printf("%lld%s", (long long)h1[i], i <= DC ? ", " : "]");
        printf(", \"detour_ring_hist_0to11\": ["); for (int i = 0; i <= DC + 1; i++) printf("%lld%s", (long long)h2[i], i <= DC ? ", " : "]");
    }
    printf("}\n");
    return 0;
}
