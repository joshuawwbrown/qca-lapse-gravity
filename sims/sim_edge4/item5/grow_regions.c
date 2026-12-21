/* grow_regions.c -- COPY of sim_timeslice/grow.c (Plan G, item 5b) with two additions, marked "PLAN G":
 *   regdump=<prefix>   at every snapshot write the per-lineage-region counts to <prefix>_<k>.reg (int64 each)
 *   mix=halve          clock rule D: the children get phase/2 and (phase+1)/2 instead of phase and phase+offset
 * Everything else is the round-C file, unchanged.
 *
 * grow.c -- time-sliced growth of a closed 3D triangulation by bisection.
 *
 * The rule never reads coordinates.  Coordinates are carried along (midpoint of the two ends of a cut link)
 * only so that the measurement tools can look at shapes afterwards.
 *
 * Rules
 *   mode=nvb     newest-vertex bisection of tagged tetrahedra (Maubach/Traxler/Stevenson).  A tetrahedron is an
 *                ordered 4-tuple (x0,x1,x2,x3) with a type g in {0,1,2}.  Its refinement edge is x0-x3.  When its
 *                clock fires it cuts that edge; every tetrahedron round the edge must be cut by the same new
 *                vertex, so any of them whose own refinement edge is a different one is refined first
 *                (conforming closure, recursive).  Children: (x0,z,x1,x2) and (x3,z,x2,x1) [g=0] or
 *                (x3,z,x1,x2) [g=1,2], type g+1 mod 3.
 *   mode=random  ablation: no labels.  The firing tetrahedron picks one of its six edges at random and the whole
 *                ring round it is cut.
 * Clocks (oververse time t, in ticks)
 *   clock=abs    a cell of generation n and phase f fires at S(n+f), S(u) = P0 (r^u - 1)/(r - 1)  (P0 u if r=1):
 *                generation n lasts P0 r^n ticks.  Children get generation n+1; the first child keeps the phase,
 *                the second gets phase + offset (mod 1).  A split forced by a neighbour keeps the forced cell's
 *                phase.  Uniform refinement is the special case "all phases 0".
 *   clock=reset  the counter restarts at birth: a child of generation n fires P0 r^n ticks after it is born.
 *
 * Usage: grow <start.bin> <outprefix> key=value ...
 *   mode=nvb|random  clock=abs|reset  offset=0  P0=1  r=1  seed=31
 *   snaps=u1,u2,...      snapshot when generation-time u is reached (time S(u)); the run ends after the last one
 *   nsnaps=n1,n2,...     (mode=random) snapshot when the number of tetrahedra first reaches n
 *   lm=<file>            landmark positions (int32 count, float32 xyz each); nearest vertex is used
 *   vg=1 dg=1 coords=0 gen=0   which snapshot files to write (vertex graph, dual graph, coordinates, generations)
 *   check=0|1            full consistency check at every snapshot
 *   series=<file>        one line per tick: tick N  cv of lineage-region counts  min and max generation  splits
 *   maxdepth=100000      closure recursion cap (a cycle or the cap ends the run with "closure_failed")
 * Start file: int32 nv, nt; float64 box; float32 xyz[nv][3]; int32 tet[nt][4]; uint8 type[nt]; float32 phase[nt];
 *             int32 region[nt].
 * Output: one JSON line per snapshot on stdout; files <outprefix>_<k>.{vg,dg,lm,dlm,vx,tx,gen}.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

typedef struct { int32_t v[4], n[4]; float ue; int32_t reg; uint8_t g, gen, pad[2]; } Tet;   /* 44 bytes */

static Tet *T; static int32_t nTcap, nTtop, nTalive, *freeT, nfree, freecap, *rpos;
static uint8_t *onstk;
static float (*X)[3]; static int32_t nV, nVcap, *vt; static double BOX;
static int MODE_RANDOM, CLOCK_RESET; static double P0 = 1, RR = 1, OFFSET = 0;
static int MIX_HALVE = 0; static const char *REGDUMP = "";   /* PLAN G */
static int32_t *ring, ringcap, *chP, *chQ;
static long n_own, n_forced, n_forced_early, depth_hist[8], maxdepth_seen, maxring, DEPTHCAP = 100000; static double early_sum; static long early_hist[10];
static int closure_failed; static const char *fail_reason = "";
static int64_t *regN; static int32_t nreg; static double regS1, regS2;
static long gencount[256]; static long splits_tick;
static double now_time, now_ue;

/* ---------- buckets of ids by tick ---------- */
typedef struct { int32_t *a; int64_t n, cap; } Vec;
static Vec *bucket; static int64_t nbucket;
static void bpush(int64_t tick, int32_t id) {
    if (tick < 0) tick = 0;
    if (tick >= nbucket) { int64_t nb = tick * 3 / 2 + 64; bucket = realloc(bucket, (size_t)nb * sizeof(Vec)); memset(bucket + nbucket, 0, (size_t)(nb - nbucket) * sizeof(Vec)); nbucket = nb; }
    Vec *b = &bucket[tick];
    if (b->n == b->cap) { b->cap = b->cap * 2 + 16; b->a = realloc(b->a, (size_t)b->cap * 4); if (!b->a) { fprintf(stderr, "grow: out of memory (bucket)\n"); exit(1); } }
    b->a[b->n++] = id;
}

static uint64_t rs[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rnd64(void) { uint64_t r = rotl(rs[1] * 5, 7) * 9, t = rs[1] << 17; rs[2] ^= rs[0]; rs[3] ^= rs[1]; rs[1] ^= rs[2]; rs[0] ^= rs[3]; rs[2] ^= t; rs[3] = rotl(rs[3], 45); return r; }
static void seed_rng(uint64_t s) { for (int i = 0; i < 4; i++) { s += 0x9E3779B97F4A7C15ULL; uint64_t z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; rs[i] = z ^ (z >> 31); } }
static void die(const char *m) { fprintf(stderr, "grow: %s\n", m); exit(1); }
static const char *arg(int argc, char **argv, const char *key, const char *def) {
    size_t l = strlen(key);
    for (int i = 3; i < argc; i++) if (!strncmp(argv[i], key, l) && argv[i][l] == '=') return argv[i] + l + 1;
    return def;
}

/* ---------- clock ---------- */
static inline double S(double u) { return RR == 1.0 ? P0 * u : P0 * (pow(RR, u) - 1.0) / (RR - 1.0); }
static inline double period(int gen) { return P0 * pow(RR, gen); }
static inline double fire_time(const Tet *t) { return CLOCK_RESET ? (double)t->ue + period(t->gen) : S((double)t->ue); }

/* ---------- tetrahedra ---------- */
static inline int alive(int32_t t) { return T[t].v[0] >= 0; }
static int32_t newslot(void) {
    if (nfree) return freeT[--nfree];
    if (nTtop == nTcap) {
        int32_t nc = nTcap + nTcap / 2 + 1024;
        T = realloc(T, (size_t)nc * sizeof(Tet)); rpos = realloc(rpos, (size_t)nc * 4); onstk = realloc(onstk, nc);
        if (!T || !rpos || !onstk) die("out of memory (tets)");
        for (int32_t i = nTcap; i < nc; i++) { rpos[i] = -1; onstk[i] = 0; T[i].v[0] = -1; }
        nTcap = nc;
    }
    return nTtop++;
}
static void freeslot(int32_t t) {
    T[t].v[0] = -1;
    if (nfree == freecap) { freecap = freecap * 2 + 1024; freeT = realloc(freeT, (size_t)freecap * 4); }
    freeT[nfree++] = t;
}
static inline int vidx(int32_t t, int32_t w) { for (int i = 0; i < 4; i++) if (T[t].v[i] == w) return i; return -1; }
static inline void relink(int32_t nb, int32_t oldt, int32_t newt) { for (int i = 0; i < 4; i++) if (T[nb].n[i] == oldt) { T[nb].n[i] = newt; return; } die("relink: neighbour does not point back"); }

/* all tetrahedra round edge (a,b), starting from t; fills ring[]; returns the count */
static int edge_ring(int32_t t, int32_t a, int32_t b) {
    int cnt = 0, ia = vidx(t, a), ib = vidx(t, b), k = 0; int32_t cur = t;
    if (ia < 0 || ib < 0) die("edge_ring: edge not in tetrahedron");
    while (k == ia || k == ib) k++;
    for (;;) {
        if (cnt == ringcap) { ringcap = ringcap * 2 + 64; ring = realloc(ring, (size_t)ringcap * 4); chP = realloc(chP, (size_t)ringcap * 4); chQ = realloc(chQ, (size_t)ringcap * 4); }
        ring[cnt++] = cur;
        int32_t away = T[cur].v[k], nxt = T[cur].n[k], keep = -1;
        for (int i = 0; i < 4; i++) { int32_t w = T[cur].v[i]; if (w != a && w != b && w != away) keep = w; }
        cur = nxt; if (cur == t) break;
        k = vidx(cur, keep); if (k < 0) die("edge_ring: lost the ring");
        if (cnt > 50000000) die("edge_ring: runaway");
    }
    return cnt;
}

static inline double mi(double d) { return d - BOX * rint(d / BOX); }
static int32_t new_vertex(int32_t p, int32_t q) {
    if (nV == nVcap) { nVcap = nVcap + nVcap / 2 + 1024; X = realloc(X, (size_t)nVcap * sizeof *X); vt = realloc(vt, (size_t)nVcap * 4); if (!X || !vt) die("out of memory (vertices)"); }
    for (int c = 0; c < 3; c++) { double x = X[p][c] + 0.5 * mi((double)X[q][c] - X[p][c]); x -= BOX * floor(x / BOX); if (x >= BOX) x = 0; X[nV][c] = (float)x; }
    return nV++;
}
static void schedule(int32_t t) { bpush((int64_t)floor(fire_time(&T[t])), t); }

/* cut every tetrahedron of ring[0..nr) (all contain p and q) with a new vertex on p-q.  initiator = the firing cell. */
static void split_ring(int nr, int32_t p, int32_t q, int32_t initiator) {
    int32_t z = new_vertex(p, q);
    if (nr > maxring) maxring = nr;
    for (int k = 0; k < nr; k++) rpos[ring[k]] = k;
    for (int k = 0; k < nr; k++) { chP[k] = newslot(); chQ[k] = newslot(); }    /* ring[] ids stay valid: slots are new */
    for (int k = 0; k < nr; k++) {
        int32_t t = ring[k]; Tet o = T[t]; int ip = -1, iq = -1;
        for (int i = 0; i < 4; i++) { if (o.v[i] == p) ip = i; else if (o.v[i] == q) iq = i; }
        Tet P = o, Q = o;
        P.v[iq] = z; Q.v[ip] = z;                         /* P keeps p, Q keeps q */
        P.n[ip] = chQ[k]; Q.n[iq] = chP[k];               /* the new inner face (z, c, d) */
        /* P.n[iq]: old face opposite q, untouched; Q.n[ip]: old face opposite p, untouched */
        if (rpos[o.n[iq]] >= 0 || rpos[o.n[ip]] >= 0) die("split_ring: ring is adjacent to itself across an outer face (start mesh too small?)");
        relink(o.n[iq], t, chP[k]); relink(o.n[ip], t, chQ[k]);
        for (int i = 0; i < 4; i++) if (i != ip && i != iq) {
            int kk = rpos[o.n[i]]; if (kk < 0) die("split_ring: side neighbour is not in the ring");
            P.n[i] = chP[kk]; Q.n[i] = chQ[kk];
        }
        P.gen = Q.gen = (uint8_t)(o.gen + 1);
        if (!MODE_RANDOM) {
            /* refinement edge is (v0,v3): reorder into the tagged form */
            int a = (ip == 0) ? 0 : 1;                    /* a = 0: P is the x0-side child */
            Tet *c0 = a == 0 ? &P : &Q, *c3 = a == 0 ? &Q : &P; Tet s0 = *c0, s3 = *c3;
            /* x0-side child has z at index 3: (x0, z, x1, x2) = old indices [0,3,1,2] */
            static const int perm0[4] = {0, 3, 1, 2}; const int permA[4] = {3, 0, 2, 1}, permB[4] = {3, 0, 1, 2};
            const int *p3 = o.g == 0 ? permA : permB;
            for (int i = 0; i < 4; i++) { c0->v[i] = s0.v[perm0[i]]; c0->n[i] = s0.n[perm0[i]]; c3->v[i] = s3.v[p3[i]]; c3->n[i] = s3.n[p3[i]]; }
            P.g = Q.g = (uint8_t)((o.g + 1) % 3);
        }
        double ph;
        if (CLOCK_RESET) { P.ue = Q.ue = (float)now_time; ph = 0; }
        else {
            ph = (double)o.ue - o.gen; if (ph < 0) ph = 0; if (ph >= 1) ph = 0.999999;
            double ph2 = ph + OFFSET; ph2 -= floor(ph2);
            if (MIX_HALVE) { ph2 = 0.5 * (ph + 1.0); ph = 0.5 * ph; }   /* PLAN G: rule D */
            /* first child (the x0-side one for nvb, the p-side one for random) keeps the phase */
            Tet *first = (!MODE_RANDOM && ip != 0) ? &Q : &P, *second = first == &P ? &Q : &P;
            first->ue = (float)(first->gen + ph); second->ue = (float)(second->gen + ph2);
        }
        T[chP[k]] = P; T[chQ[k]] = Q;
        for (int i = 0; i < 4; i++) { vt[P.v[i]] = chP[k]; vt[Q.v[i]] = chQ[k]; }
        /* bookkeeping */
        if (t == initiator) n_own++;
        else {
            n_forced++;
            double early = CLOCK_RESET ? (fire_time(&o) - now_time) / period(o.gen) : (double)o.ue - now_ue;
            if (early > 1e-6) { n_forced_early++; early_sum += early; int hb = (int)(early * 10); if (hb > 9) hb = 9; if (hb < 0) hb = 0; early_hist[hb]++; }
        }
        gencount[o.gen]--; gencount[o.gen + 1] += 2;
        { int64_t c = regN[o.reg]; regS2 += 2.0 * c + 1.0; regS1 += 1.0; regN[o.reg] = c + 1; }
        splits_tick++;
    }
    for (int k = 0; k < nr; k++) { rpos[ring[k]] = -1; freeslot(ring[k]); }
    for (int k = 0; k < nr; k++) { schedule(chP[k]); schedule(chQ[k]); }
    nTalive += nr;
}

/* newest-vertex bisection with conforming closure */
static void refine(int32_t t, long depth, int32_t initiator) {
    if (closure_failed) return;
    if (depth > maxdepth_seen) maxdepth_seen = depth;
    if (depth > DEPTHCAP) { closure_failed = 1; fail_reason = "recursion cap"; return; }
    onstk[t] = 1;
    int nr;
    for (;;) {
        int32_t p = T[t].v[0], q = T[t].v[3], bad = -1;
        nr = edge_ring(t, p, q);
        for (int k = 0; k < nr; k++) { const Tet *o = &T[ring[k]]; if (!((o->v[0] == p && o->v[3] == q) || (o->v[0] == q && o->v[3] == p))) { bad = ring[k]; break; } }
        if (bad < 0) break;
        if (onstk[bad]) { closure_failed = 1; fail_reason = "cycle"; onstk[t] = 0; return; }
        refine(bad, depth + 1, -1);
        if (closure_failed) { onstk[t] = 0; return; }
    }
    onstk[t] = 0;
    depth_hist[depth < 7 ? depth : 7]++;
    split_ring(nr, T[t].v[0], T[t].v[3], initiator);
}
static void fire(int32_t t) {
    now_ue = T[t].ue;
    if (MODE_RANDOM) {
        static const int EP[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
        int e = (int)(((rnd64() >> 32) * 6ULL) >> 32); int32_t p = T[t].v[EP[e][0]], q = T[t].v[EP[e][1]];
        int nr = edge_ring(t, p, q); split_ring(nr, p, q, t);
    } else refine(t, 0, t);
}

/* ---------- consistency check ---------- */
static void check(void) {
    for (int32_t t = 0; t < nTtop; t++) if (alive(t)) for (int i = 0; i < 4; i++) {
        int32_t nb = T[t].n[i]; if (nb < 0 || nb >= nTtop || !alive(nb) || nb == t) die("check: bad neighbour");
        int j = -1; for (int k = 0; k < 4; k++) if (T[nb].n[k] == t) { if (j >= 0) die("check: two shared faces"); j = k; }
        if (j < 0) die("check: neighbour does not point back");
        for (int a = 0; a < 4; a++) if (a != i && vidx(nb, T[t].v[a]) < 0) die("check: shared face has different vertices");
        if (vidx(nb, T[t].v[i]) >= 0) die("check: neighbour contains the opposite vertex");
        if (T[nb].v[j] == T[t].v[i]) die("check: degenerate pair");
    }
}

/* ---------- snapshot ---------- */
static int cmp32(const void *a, const void *b) { int32_t x = *(const int32_t *)a, y = *(const int32_t *)b; return (x > y) - (x < y); }
static void wr(FILE *f, const void *p, size_t sz, size_t n) { if (fwrite(p, sz, n, f) != n) die("write failed"); }
static float *LMX; static int32_t nlm;
static int want_vg = 1, want_dg = 1, want_coords = 0, want_gen = 0, docheck = 0;

static void jacobi3(double A[3][3], double ev[3]) {       /* eigenvalues of a symmetric 3x3 matrix */
    double a[3][3]; memcpy(a, A, sizeof a);
    for (int it = 0; it < 60; it++) for (int p = 0; p < 2; p++) for (int q = p + 1; q < 3; q++) {
        if (fabs(a[p][q]) < 1e-300) continue;
        double th = 0.5 * atan2(2 * a[p][q], a[q][q] - a[p][p]), c = cos(th), s = sin(th);
        for (int k = 0; k < 3; k++) { double x = a[k][p], y = a[k][q]; a[k][p] = c * x - s * y; a[k][q] = s * x + c * y; }
        for (int k = 0; k < 3; k++) { double x = a[p][k], y = a[q][k]; a[p][k] = c * x - s * y; a[q][k] = s * x + c * y; }
    }
    for (int i = 0; i < 3; i++) ev[i] = a[i][i];
}

static void snapshot(const char *prefix, int idx, double u, double cpu) {
    char name[1024]; FILE *f;
    if (docheck) check();
    int32_t *map = malloc((size_t)nTtop * 4); int64_t N = 0;
    for (int32_t t = 0; t < nTtop; t++) map[t] = alive(t) ? (int32_t)N++ : -1;
    if (N != nTalive) die("snapshot: alive count mismatch");
    /* generations, cross-generation faces, same-generation components */
    int gmin = 255, gmax = 0; long crossf = 0; for (int g = 0; g < 256; g++) if (gencount[g]) { if (g < gmin) gmin = g; if (g > gmax) gmax = g; }
    for (int32_t t = 0; t < nTtop; t++) if (alive(t)) for (int i = 0; i < 4; i++) if (T[T[t].n[i]].gen != T[t].gen) crossf++;
    long ncomp[2] = {0, 0}, bigcomp[2] = {0, 0};
    if (gmax == gmin + 1) {
        uint8_t *seen = calloc(nTtop, 1); int32_t *q = malloc((size_t)N * 4);
        for (int32_t s = 0; s < nTtop; s++) if (alive(s) && !seen[s]) {
            int cls = T[s].gen - gmin; int64_t head = 0, tail = 0; seen[s] = 1; q[tail++] = s;
            while (head < tail) { int32_t x = q[head++]; for (int i = 0; i < 4; i++) { int32_t w = T[x].n[i]; if (!seen[w] && T[w].gen == T[s].gen) { seen[w] = 1; q[tail++] = w; } } }
            ncomp[cls]++; if (tail > bigcomp[cls]) bigcomp[cls] = tail;
        }
        free(seen); free(q);
    }
    /* shapes (measurement only): refinement-edge orientation tensor and mean-ratio quality */
    double Q[3][3] = {{0}}, qev[3] = {0, 0, 0}, etamin = 1e9, etasum = 0; long etahist[20] = {0};
    for (int32_t t = 0; t < nTtop; t++) if (alive(t)) {
        double e[3][3], l2 = 0; const Tet *o = &T[t];
        for (int k = 1; k < 4; k++) for (int c = 0; c < 3; c++) e[k - 1][c] = mi((double)X[o->v[k]][c] - X[o->v[0]][c]);
        for (int a = 0; a < 3; a++) { l2 += e[a][0] * e[a][0] + e[a][1] * e[a][1] + e[a][2] * e[a][2]; for (int b = a + 1; b < 3; b++) { double d2 = 0; for (int c = 0; c < 3; c++) d2 += (e[a][c] - e[b][c]) * (e[a][c] - e[b][c]); l2 += d2; } }
        double vol = fabs(e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0])) / 6.0;
        double eta = l2 > 0 ? 12.0 * pow(3.0 * vol, 2.0 / 3.0) / l2 : 0; if (eta < etamin) etamin = eta; etasum += eta; int hb = (int)(eta * 20); if (hb > 19) hb = 19; if (hb < 0) hb = 0; etahist[hb]++;
        double *r = e[2], nn = sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        if (nn > 0) for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) Q[a][b] += r[a] * r[b] / (nn * nn);
    }
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) Q[a][b] /= (double)N;
    jacobi3(Q, qev);
    /* landmarks: nearest vertex to each landmark position */
    int32_t *lmv = NULL;
    if (nlm) {
        lmv = malloc((size_t)nlm * 4);
        for (int l = 0; l < nlm; l++) { double best = 1e300; int32_t bi = -1;
            for (int32_t v = 0; v < nV; v++) { double d2 = 0; for (int c = 0; c < 3; c++) { double d = mi((double)X[v][c] - LMX[3 * l + c]); d2 += d * d; } if (d2 < best) { best = d2; bi = v; } }
            lmv[l] = bi; }
        snprintf(name, sizeof name, "%s_%d.lm", prefix, idx); f = fopen(name, "wb"); if (!f) die("cannot write lm"); wr(f, &nlm, 4, 1); wr(f, lmv, 4, nlm); fclose(f);
        snprintf(name, sizeof name, "%s_%d.dlm", prefix, idx); f = fopen(name, "wb"); if (!f) die("cannot write dlm"); wr(f, &nlm, 4, 1);
        for (int l = 0; l < nlm; l++) { int32_t t = vt[lmv[l]]; if (!alive(t) || vidx(t, lmv[l]) < 0) die("snapshot: stale vertex-to-tetrahedron pointer"); int32_t m = map[t]; wr(f, &m, 4, 1); }
        fclose(f);
    }
    /* dual graph: degree 4 everywhere */
    if (want_dg) {
        snprintf(name, sizeof name, "%s_%d.dg", prefix, idx); f = fopen(name, "wb"); if (!f) die("cannot write dg");
        int64_t hdr[2] = {N, 4 * N}; wr(f, hdr, 8, 2);
        enum { CH = 1 << 16 }; int64_t *ob = malloc(CH * 8); int32_t *ab = malloc(CH * 4); int64_t k = 0;
        for (int64_t i = 0; i <= N; i++) { ob[k++] = 4 * i; if (k == CH) { wr(f, ob, 8, k); k = 0; } } if (k) wr(f, ob, 8, k);
        k = 0; for (int32_t t = 0; t < nTtop; t++) if (alive(t)) { for (int i = 0; i < 4; i++) ab[k++] = map[T[t].n[i]]; if (k == CH) { wr(f, ab, 4, k); k = 0; } } if (k) wr(f, ab, 4, k);
        fclose(f); free(ob); free(ab);
    }
    /* vertex graph: unique edges.  Bucket the six edges of every tetrahedron by their lower end, sort, unique. */
    int64_t E = -1;
    if (want_vg || docheck) {
        static const int EP[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
        int64_t *off = calloc((size_t)nV + 1, 8); int32_t *hi = malloc((size_t)N * 6 * 4); if (!off || !hi) die("out of memory (vertex graph)");
        for (int32_t t = 0; t < nTtop; t++) if (alive(t)) for (int e = 0; e < 6; e++) { int32_t a = T[t].v[EP[e][0]], b = T[t].v[EP[e][1]]; off[(a < b ? a : b) + 1]++; }
        for (int32_t v = 0; v < nV; v++) off[v + 1] += off[v];
        int64_t *pos = malloc((size_t)nV * 8); memcpy(pos, off, (size_t)nV * 8);
        for (int32_t t = 0; t < nTtop; t++) if (alive(t)) for (int e = 0; e < 6; e++) { int32_t a = T[t].v[EP[e][0]], b = T[t].v[EP[e][1]]; if (a < b) hi[pos[a]++] = b; else hi[pos[b]++] = a; }
        int64_t *deg = calloc((size_t)nV + 1, 8); E = 0;
        for (int32_t v = 0; v < nV; v++) {
            int64_t a = off[v], b = off[v + 1], w = a; if (b > a) qsort(hi + a, (size_t)(b - a), 4, cmp32);
            for (int64_t k = a; k < b; k++) if (k == a || hi[k] != hi[k - 1]) { hi[w++] = hi[k]; deg[v + 1]++; deg[hi[k] + 1]++; E++; }
            pos[v] = w;                                    /* end of the unique part */
        }
        if (want_vg) {
            for (int32_t v = 0; v < nV; v++) deg[v + 1] += deg[v];
            int32_t *adj = malloc((size_t)(2 * E) * 4); int64_t *fill = malloc((size_t)nV * 8); if (!adj || !fill) die("out of memory (vertex graph)"); memcpy(fill, deg, (size_t)nV * 8);
            for (int32_t v = 0; v < nV; v++) for (int64_t k = off[v]; k < pos[v]; k++) { adj[fill[v]++] = hi[k]; adj[fill[hi[k]]++] = v; }
            snprintf(name, sizeof name, "%s_%d.vg", prefix, idx); f = fopen(name, "wb"); if (!f) die("cannot write vg");
            int64_t hdr[2] = {nV, 2 * E}; wr(f, hdr, 8, 2); wr(f, deg, 8, (size_t)nV + 1); wr(f, adj, 4, (size_t)(2 * E)); fclose(f); free(adj); free(fill);
        }
        free(off); free(hi); free(pos); free(deg);
    }
    if (want_coords) {
        snprintf(name, sizeof name, "%s_%d.vx", prefix, idx); f = fopen(name, "wb"); if (!f) die("cannot write vx"); wr(f, X, sizeof *X, nV); fclose(f);
        snprintf(name, sizeof name, "%s_%d.tx", prefix, idx); f = fopen(name, "wb"); if (!f) die("cannot write tx");
        enum { CH = 1 << 15 }; float *b = malloc(CH * 12); int64_t k = 0;
        for (int32_t t = 0; t < nTtop; t++) if (alive(t)) { const Tet *o = &T[t];
            for (int c = 0; c < 3; c++) { double x = X[o->v[0]][c] + 0.25 * (mi((double)X[o->v[1]][c] - X[o->v[0]][c]) + mi((double)X[o->v[2]][c] - X[o->v[0]][c]) + mi((double)X[o->v[3]][c] - X[o->v[0]][c])); x -= BOX * floor(x / BOX); b[3 * k + c] = (float)x; }
            if (++k == CH) { wr(f, b, 12, k); k = 0; } }
        if (k) wr(f, b, 12, k); fclose(f); free(b);
    }
    if (want_gen) {
        snprintf(name, sizeof name, "%s_%d.gen", prefix, idx); f = fopen(name, "wb"); if (!f) die("cannot write gen");
        for (int32_t t = 0; t < nTtop; t++) if (alive(t)) wr(f, &T[t].gen, 1, 1); fclose(f);
    }
    free(map); free(lmv);
    if (*REGDUMP) { snprintf(name, sizeof name, "%s_%d.reg", REGDUMP, idx); f = fopen(name, "wb"); if (!f) die("cannot write reg"); wr(f, regN, 8, nreg); fclose(f); }   /* PLAN G */
    double rm = regS1 / nreg, rv = regS2 / nreg - rm * rm;
    printf("{\"snap\": %d, \"u\": %.4f, \"time\": %.3f, \"tets\": %lld, \"vertices\": %d, \"edges\": %lld, \"euler\": %lld, \"checked\": %d, "
           "\"gen_min\": %d, \"gen_max\": %d, \"gen_counts\": [", idx, u, S(u), (long long)N, nV, (long long)E, E >= 0 ? (long long)(nV - E + N) : -999LL, docheck, gmin, gmax);
    for (int g = gmin; g <= gmax; g++) printf("%ld%s", gencount[g], g < gmax ? ", " : "");
    printf("], \"cross_gen_face_share\": %.6f, \"same_gen_components\": [%ld, %ld], \"same_gen_largest\": [%ld, %ld], "
           "\"region_count_cv\": %.5f, \"own\": %ld, \"forced\": %ld, \"forced_early\": %ld, \"forced_early_mean\": %.4f, \"early_hist\": [",
           (double)crossf / (4.0 * N), ncomp[0], ncomp[1], bigcomp[0], bigcomp[1], sqrt(rv > 0 ? rv : 0) / rm, n_own, n_forced, n_forced_early, n_forced_early ? early_sum / n_forced_early : 0.0);
    for (int i = 0; i < 10; i++) printf("%ld%s", early_hist[i], i < 9 ? ", " : "");
    printf("], \"max_depth\": %ld, \"depth_hist\": [", maxdepth_seen);
    for (int i = 0; i < 8; i++) printf("%ld%s", depth_hist[i], i < 7 ? ", " : "");
    printf("], \"max_ring\": %ld, \"refedge_orient_eig\": [%.5f, %.5f, %.5f], \"shape_eta_min\": %.5f, \"shape_eta_mean\": %.5f, \"shape_eta_hist20\": [", maxring, qev[0], qev[1], qev[2], etamin, etasum / N);
    for (int i = 0; i < 20; i++) printf("%ld%s", etahist[i], i < 19 ? ", " : "");
    printf("], \"cpu_s\": %.1f}\n", cpu); fflush(stdout);
}

typedef struct { int32_t a, b, c, t; } Face;
static int cmpf(const void *x, const void *y) { const Face *p = x, *q = y; if (p->a != q->a) return (p->a > q->a) - (p->a < q->a); if (p->b != q->b) return (p->b > q->b) - (p->b < q->b); return (p->c > q->c) - (p->c < q->c); }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static int parse_list(const char *s, double *out, int max) { int n = 0; while (*s && n < max) { out[n++] = strtod(s, (char **)&s); if (*s == ',') s++; } return n; }

int main(int argc, char **argv) {
    if (argc < 3) die("usage: grow start.bin outprefix key=value ...");
    MODE_RANDOM = !strcmp(arg(argc, argv, "mode", "nvb"), "random"); CLOCK_RESET = !strcmp(arg(argc, argv, "clock", "abs"), "reset");
    OFFSET = atof(arg(argc, argv, "offset", "0")); P0 = atof(arg(argc, argv, "P0", "1")); RR = atof(arg(argc, argv, "r", "1"));
    want_vg = atoi(arg(argc, argv, "vg", "1")); want_dg = atoi(arg(argc, argv, "dg", "1")); want_coords = atoi(arg(argc, argv, "coords", "0")); want_gen = atoi(arg(argc, argv, "gen", "0"));
    docheck = atoi(arg(argc, argv, "check", "0")); DEPTHCAP = atol(arg(argc, argv, "maxdepth", "100000"));
    seed_rng(strtoull(arg(argc, argv, "seed", "31"), 0, 10));
    MIX_HALVE = !strcmp(arg(argc, argv, "mix", ""), "halve"); REGDUMP = arg(argc, argv, "regdump", "");   /* PLAN G */
    double snaps[64], nsnaps[64]; int ns = parse_list(arg(argc, argv, "snaps", ""), snaps, 64), nns = parse_list(arg(argc, argv, "nsnaps", ""), nsnaps, 64);
    qsort(snaps, ns, 8, cmpd); qsort(nsnaps, nns, 8, cmpd);
    if (!ns && !nns) die("give snaps= or nsnaps=");
    const char *series = arg(argc, argv, "series", ""), *lmfile = arg(argc, argv, "lm", "");
    clock_t c0 = clock();

    FILE *f = fopen(argv[1], "rb"); if (!f) die("cannot open start mesh"); int32_t nv0, nt0;
    if (fread(&nv0, 4, 1, f) != 1 || fread(&nt0, 4, 1, f) != 1 || fread(&BOX, 8, 1, f) != 1) die("bad start header");
    nVcap = nv0 + 1024; X = malloc((size_t)nVcap * sizeof *X); vt = malloc((size_t)nVcap * 4); nV = nv0;
    if (fread(X, sizeof *X, nv0, f) != (size_t)nv0) die("short start file (coords)");
    int32_t (*tv)[4] = malloc((size_t)nt0 * 16); uint8_t *ty = malloc(nt0); float *ph = malloc((size_t)nt0 * 4); int32_t *rg = malloc((size_t)nt0 * 4);
    if (fread(tv, 16, nt0, f) != (size_t)nt0 || fread(ty, 1, nt0, f) != (size_t)nt0 || fread(ph, 4, nt0, f) != (size_t)nt0 || fread(rg, 4, nt0, f) != (size_t)nt0) die("short start file");
    fclose(f);
    if (*lmfile) { f = fopen(lmfile, "rb"); if (!f) die("cannot open landmark positions"); if (fread(&nlm, 4, 1, f) != 1) die("bad landmark file"); LMX = malloc((size_t)nlm * 12); if (fread(LMX, 12, nlm, f) != (size_t)nlm) die("short landmark file"); fclose(f); }
    nreg = 0; for (int32_t t = 0; t < nt0; t++) if (rg[t] >= nreg) nreg = rg[t] + 1;
    regN = calloc(nreg, 8);
    for (int32_t t = 0; t < nt0; t++) {
        int32_t s = newslot(); Tet *o = &T[s];
        for (int i = 0; i < 4; i++) { o->v[i] = tv[t][i]; o->n[i] = -1; vt[tv[t][i]] = s; }
        o->g = ty[t]; o->gen = 0; o->reg = rg[t]; o->ue = CLOCK_RESET ? (float)((ph[t] - 1.0) * P0) : ph[t];
        regN[rg[t]]++;
    }
    nTalive = nt0; gencount[0] = nt0;
    for (int r = 0; r < nreg; r++) { regS1 += regN[r]; regS2 += (double)regN[r] * regN[r]; }
    /* face neighbours by sorting the 4 nt0 faces */
    { Face *F = malloc((size_t)nt0 * 4 * sizeof(Face));
      for (int32_t t = 0; t < nt0; t++) for (int i = 0; i < 4; i++) { int32_t w[3]; int k = 0; for (int j = 0; j < 4; j++) if (j != i) w[k++] = tv[t][j];
          if (w[0] > w[1]) { int32_t x = w[0]; w[0] = w[1]; w[1] = x; } if (w[1] > w[2]) { int32_t x = w[1]; w[1] = w[2]; w[2] = x; } if (w[0] > w[1]) { int32_t x = w[0]; w[0] = w[1]; w[1] = x; }
          F[4 * t + i] = (Face){w[0], w[1], w[2], 4 * t + i}; }
      qsort(F, (size_t)nt0 * 4, sizeof(Face), cmpf);
      for (int64_t k = 0; k < 4LL * nt0; k += 2) {
          if (k + 1 >= 4LL * nt0 || F[k].a != F[k + 1].a || F[k].b != F[k + 1].b || F[k].c != F[k + 1].c) die("start mesh: a face does not occur exactly twice");
          if (k + 2 < 4LL * nt0 && F[k].a == F[k + 2].a && F[k].b == F[k + 2].b && F[k].c == F[k + 2].c) die("start mesh: a face occurs more than twice");
          T[F[k].t / 4].n[F[k].t % 4] = F[k + 1].t / 4; T[F[k + 1].t / 4].n[F[k + 1].t % 4] = F[k].t / 4; }
      free(F); }
    free(tv); free(ty); free(ph); free(rg);
    check();
    for (int32_t t = 0; t < nt0; t++) schedule(t);

    FILE *fs = *series ? fopen(series, "w") : NULL;
    int si = 0, nsi = 0, idx = 0; double tend = (ns && !nns) ? S(snaps[ns - 1]) : 1e300;
    for (int64_t tick = 0; ; tick++) {
        splits_tick = 0;
        int pass_more = 1;
        while (pass_more) {
            /* next snapshot time inside this tick, if any */
            double limit = 1e300; int snap_now = 0;
            if (si < ns && floor(S(snaps[si])) <= tick) { limit = S(snaps[si]); snap_now = 1; }
            {   /* bucket[] and its arrays can move while cells fire (children are scheduled), so index afresh each time */
                for (int64_t k = 0; tick < nbucket && k < bucket[tick].n && !closure_failed; k++) {
                    int32_t t = bucket[tick].a[k]; if (!alive(t)) continue;
                    double ft = fire_time(&T[t]); if ((int64_t)floor(ft) != tick && !(tick == 0 && ft < 0)) continue;
                    if (ft >= limit) continue;
                    now_time = ft > tick ? ft : (double)tick; fire(t);
                    if (nsi < nns && nTalive >= nsnaps[nsi]) { snapshot(argv[2], idx++, -1, (double)(clock() - c0) / CLOCKS_PER_SEC); nsi++; if (nsi == nns && si == ns) goto done; }
                } }
            if (closure_failed) { printf("{\"closure_failed\": \"%s\", \"tick\": %lld, \"tets\": %d, \"max_depth\": %ld}\n", fail_reason, (long long)tick, nTalive, maxdepth_seen); goto done; }
            if (snap_now) { snapshot(argv[2], idx++, snaps[si], (double)(clock() - c0) / CLOCKS_PER_SEC); si++; if (si == ns && nsi == nns) goto done; }
            else pass_more = 0;
        }
        if (tick < nbucket) { free(bucket[tick].a); bucket[tick].a = NULL; bucket[tick].n = bucket[tick].cap = 0; }
        if (fs) { int gmin = 255, gmax = 0; for (int g = 0; g < 256; g++) if (gencount[g]) { if (g < gmin) gmin = g; if (g > gmax) gmax = g; }
            double rm = regS1 / nreg, rv = regS2 / nreg - rm * rm; fprintf(fs, "%lld %d %.6f %d %d %ld\n", (long long)tick, nTalive, sqrt(rv > 0 ? rv : 0) / rm, gmin, gmax, splits_tick); }
        if ((double)tick > tend + 1 && !nns) break;
        if (tick > 100000000) die("ran past the tick limit");
    }
done:
    if (fs) fclose(fs);
    fprintf(stderr, "grow: %d tets, %d vertices, own %ld forced %ld, max depth %ld, max ring %ld, cpu %.1fs\n", nTalive, nV, n_own, n_forced, maxdepth_seen, maxring, (double)(clock() - c0) / CLOCKS_PER_SEC);
    return 0;
}
