/* pachner.c -- coordinate-free growth of a 3D triangulation by Pachner moves.
 *
 * State: a closed combinatorial 3-manifold (simplicial complex): tetrahedra with 4 vertices and 4 face
 * neighbours.  No coordinates are stored or used.  A "cell" of the network is a vertex; links are edges.
 *
 * Moves
 *   birth  : birth=insert: 1->4 move.  A cell v is chosen, then one of the tetrahedra around it; the new cell
 *            is put inside (no existing link is cut).
 *            birth=bisect: a cell v is chosen, then a link v-w (random tetrahedron round v, random other
 *            corner); the new cell is put ON the link: v-w is cut and replaced by v-x-w (stellar subdivision
 *            of the edge, itself a composition of Pachner moves).
 *   flips  : 2->3 and 3->2 moves on E = sum_edges (valence - q0)^2 (+ alpha * sum_cells (degree - n0)^2).
 *            relax=1: greedy.  After every birth or death the tetrahedra around all touched edges are
 *            re-examined until no examined flip lowers E (T = 0).
 *            thermal=R beta=B: instead, R random flip attempts per birth anywhere in the network, accepted
 *            with probability min(1, exp(-B dE)).
 *   death  : (optional) a cell is merged into a random neighbour (edge contraction, link condition checked).
 * Every move is checked so that the complex stays simplicial (no double edges, no double triangles).
 *
 * Usage: pachner <tets.bin> <regions.bin> <landmarks.bin> <outprefix> key=value ...
 *   mode=poisson|gen|pertet   who gives birth: random cell | every cell once per generation | random tetrahedron
 *   birth=insert|bisect       relax=1|0   thermal=0 beta=1.0   q0=5.0   alpha=0.0  n0=12
 *   death=0.0                 deaths per birth (e.g. 0.6667 for birth:death = 3:2)
 *   nfinal=1280000  seed=11   check=0|1 (full consistency check at every snapshot)
 * Output: <outprefix>_<j>.vg (cell graph), .dg (dual graph), .lm / .dlm (landmarks), and one JSON line per
 * snapshot on stdout.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

typedef struct { int v[4]; int n[4]; } Tet;

static Tet *T; static int nTcap, nTtop, nTalive; static int *freeT; static int nfree, freecap;
static int *stampT; static int curstamp = 1; static uint8_t *onstack;
static int *vt, *deg, *reg, *apos, *alist; static int nVcap, nVtop, nValive;
static int *vmark; static int vstamp = 1;
static uint64_t *hk; static int *hv; static uint64_t hmask, hcount; static int hbits;
static double Q0 = 5.0, ALPHA = 0.0, NDEG0 = 12.0, BETA = 1.0;
static long n14, nbis, n23, n32, ndeath, ndeathfail, ntry23, ntry32;
static int *dstack; static int dtop, dcap;

/* ---------- random numbers: xoshiro256** ---------- */
static uint64_t rs[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rnd64(void) {
    uint64_t r = rotl(rs[1] * 5, 7) * 9, t = rs[1] << 17;
    rs[2] ^= rs[0]; rs[3] ^= rs[1]; rs[1] ^= rs[2]; rs[0] ^= rs[3]; rs[2] ^= t; rs[3] = rotl(rs[3], 45); return r;
}
static void seed_rng(uint64_t s) { for (int i = 0; i < 4; i++) { s += 0x9E3779B97F4A7C15ULL; uint64_t z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; rs[i] = z ^ (z >> 31); } }
static inline int rndint(int n) { return (int)(((rnd64() >> 32) * (uint64_t)n) >> 32); }
static inline double rnd01(void) { return (rnd64() >> 11) * (1.0 / 9007199254740992.0); }
static inline int accept(double dE, int mode);

static void die(const char *m) { fprintf(stderr, "pachner: %s\n", m); exit(1); }

/* ---------- edge hash: (u,v) -> valence (number of tetrahedra round the edge) ---------- */
static inline uint64_t ekey(int a, int b) { if (a > b) { int t = a; a = b; b = t; } return ((uint64_t)(a + 1) << 32) | (uint32_t)(b + 1); }
static inline uint64_t hpos(uint64_t k) { return (k * 0x9E3779B97F4A7C15ULL) >> (64 - hbits); }
static void hinit(int bits) { hbits = bits; hmask = (1ULL << bits) - 1; hk = calloc(hmask + 1, 8); hv = malloc((hmask + 1) * 4); hcount = 0; if (!hk || !hv) die("out of memory (hash)"); }
static void hgrow(void) {
    uint64_t *ok = hk; int *ov = hv; uint64_t on = hmask + 1; hinit(hbits + 1);
    for (uint64_t i = 0; i < on; i++) if (ok[i]) { uint64_t j = hpos(ok[i]); while (hk[j]) j = (j + 1) & hmask; hk[j] = ok[i]; hv[j] = ov[i]; hcount++; }
    free(ok); free(ov);
}
static inline int hget(int a, int b) { uint64_t k = ekey(a, b), i = hpos(k); while (hk[i]) { if (hk[i] == k) return hv[i]; i = (i + 1) & hmask; } return 0; }
static void hadd(int a, int b, int d) {
    uint64_t k = ekey(a, b), i = hpos(k);
    while (hk[i]) {
        if (hk[i] == k) {
            hv[i] += d;
            if (hv[i] == 0) {            /* delete with backward shift */
                uint64_t j = i;
                for (;;) { j = (j + 1) & hmask; if (!hk[j]) break; uint64_t h = hpos(hk[j]); if (((j - h) & hmask) >= ((j - i) & hmask)) { hk[i] = hk[j]; hv[i] = hv[j]; i = j; } }
                hk[i] = 0; hcount--; deg[a]--; deg[b]--;
            }
            return;
        }
        i = (i + 1) & hmask;
    }
    if (d <= 0) die("edge hash: decrement of a missing edge");
    hk[i] = k; hv[i] = d; hcount++; deg[a]++; deg[b]++;
    if (hcount * 2 > hmask + 1) hgrow();
}

/* ---------- tetrahedra ---------- */
static const int EP[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
static inline int alive(int t) { return T[t].v[0] >= 0; }
static int newtet(int a, int b, int c, int d) {
    int t;
    if (nfree) t = freeT[--nfree];
    else {
        if (nTtop == nTcap) { nTcap = nTcap * 3 / 2 + 16; T = realloc(T, (size_t)nTcap * sizeof(Tet)); stampT = realloc(stampT, (size_t)nTcap * 4); onstack = realloc(onstack, nTcap);
            if (!T || !stampT || !onstack) die("out of memory (tets)");
            memset(stampT + nTtop, 0, (size_t)(nTcap - nTtop) * 4); memset(onstack + nTtop, 0, nTcap - nTtop); }
        t = nTtop++;
    }
    T[t].v[0] = a; T[t].v[1] = b; T[t].v[2] = c; T[t].v[3] = d; T[t].n[0] = T[t].n[1] = T[t].n[2] = T[t].n[3] = -1;
    for (int e = 0; e < 6; e++) hadd(T[t].v[EP[e][0]], T[t].v[EP[e][1]], +1);
    vt[a] = vt[b] = vt[c] = vt[d] = t; nTalive++; return t;
}
static void killtet(int t) {
    for (int e = 0; e < 6; e++) hadd(T[t].v[EP[e][0]], T[t].v[EP[e][1]], -1);
    T[t].v[0] = -1; nTalive--;
    if (nfree == freecap) { freecap = freecap * 2 + 1024; freeT = realloc(freeT, (size_t)freecap * 4); }
    freeT[nfree++] = t;
}
static inline int vidx(int t, int w) { for (int i = 0; i < 4; i++) if (T[t].v[i] == w) return i; return -1; }
static inline int nidx(int t, int nb) { for (int i = 0; i < 4; i++) if (T[t].n[i] == nb) return i; return -1; }
static inline void relink(int nb, int oldt, int newt) { int i = nidx(nb, oldt); if (i < 0) die("relink: neighbour does not point back"); T[nb].n[i] = newt; }
static inline int has(int t, int w) { return T[t].v[0] == w || T[t].v[1] == w || T[t].v[2] == w || T[t].v[3] == w; }

static inline void push(int t) {
    if (onstack[t]) return;
    if (dtop == dcap) { dcap = dcap * 2 + 1024; dstack = realloc(dstack, (size_t)dcap * 4); }
    onstack[t] = 1; dstack[dtop++] = t;
}
/* all tetrahedra round edge (a,b), starting from t (which contains a and b); returns count, fills out[] up to max */
static int edge_ring(int t, int a, int b, int *out, int max) {
    int cnt = 0, cur = t, ia = vidx(cur, a), ib = vidx(cur, b), k = 0;
    while (k == ia || k == ib) k++;                       /* k: index of the vertex we walk away from */
    for (;;) {
        if (cnt < max) out[cnt] = cur;
        cnt++;
        int away = T[cur].v[k], nxt = T[cur].n[k];
        /* in nxt, the vertex not shared with cur is the new one; we next walk away from the other old one */
        int keep = -1; for (int i = 0; i < 4; i++) { int w = T[cur].v[i]; if (w != a && w != b && w != away) keep = w; }
        cur = nxt; if (cur == t) break;
        k = vidx(cur, keep); if (k < 0) die("edge_ring: lost the ring");
        if (cnt > 100000000) die("edge_ring: runaway");
    }
    return cnt;
}
static void push_edge_stars(int t) {     /* mark every tetrahedron that shares an edge with t for re-examination */
    int buf[64];
    for (int e = 0; e < 6; e++) {
        int a = T[t].v[EP[e][0]], b = T[t].v[EP[e][1]];
        int q = hget(a, b);
        if (q <= 64) { int c = edge_ring(t, a, b, buf, 64); for (int i = 0; i < c; i++) push(buf[i]); }
        else push(t);                                      /* very high valence edge: skip the long ring */
    }
}

/* star of a vertex: all tetrahedra containing v */
static int *sbuf; static int scap;
static int star(int v) {
    int cnt = 0; curstamp++;
    if (scap < 64) { scap = 64; sbuf = realloc(sbuf, (size_t)scap * 4); }
    sbuf[cnt++] = vt[v]; stampT[vt[v]] = curstamp;
    for (int h = 0; h < cnt; h++) {
        int t = sbuf[h];
        for (int i = 0; i < 4; i++) {
            if (T[t].v[i] == v) continue;
            int nb = T[t].n[i];
            if (stampT[nb] != curstamp) { stampT[nb] = curstamp; if (cnt == scap) { scap *= 2; sbuf = realloc(sbuf, (size_t)scap * 4); } sbuf[cnt++] = nb; }
        }
    }
    return cnt;
}

/* ---------- energy ---------- */
/* mode 1: accept only if E goes down; mode 2: Metropolis at inverse temperature BETA */
static inline int accept(double dE, int mode) { if (mode == 1) return dE < -1e-9; return dE <= 0 || rnd01() < exp(-BETA * dE); }
static inline double fq(int q) { double d = q - Q0; return d * d; }
static inline double gn(int n) { double d = n - NDEG0; return d * d; }

/* ---------- moves ---------- */
static void move14(int t, int x) {
    int v[4], n[4], nt[4];
    for (int i = 0; i < 4; i++) { v[i] = T[t].v[i]; n[i] = T[t].n[i]; }
    for (int i = 0; i < 4; i++) { int w[4] = {v[0], v[1], v[2], v[3]}; w[i] = x; nt[i] = newtet(w[0], w[1], w[2], w[3]); }
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) T[nt[i]].n[j] = (j == i) ? n[i] : nt[j];
        relink(n[i], t, nt[i]);
    }
    killtet(t); n14++;
    for (int i = 0; i < 4; i++) push_edge_stars(nt[i]);
}

/* 2->3 across the face of t1 opposite its vertex index i.  greedy: 0 = always, 1 = only if E goes down, 2 = Metropolis.  Returns 1 if done. */
static int try23(int t1, int i, int greedy) {
    int t2 = T[t1].n[i], d = T[t1].v[i], j = nidx(t2, t1);
    if (j < 0) die("try23: asymmetric neighbours");
    int e = T[t2].v[j], f[3], k = 0;
    for (int m = 0; m < 4; m++) if (m != i) f[k++] = T[t1].v[m];
    ntry23++;
    if (d == e || hget(d, e)) return 0;                     /* edge d-e already exists: move not allowed */
    if (greedy) {
        double dE = fq(3);
        for (int m = 0; m < 3; m++) {
            int q = hget(f[m], f[(m + 1) % 3]); if (q < 4) return 0; dE += fq(q - 1) - fq(q);
            int qd = hget(d, f[m]), qe = hget(e, f[m]); dE += fq(qd + 1) - fq(qd) + fq(qe + 1) - fq(qe);
        }
        if (ALPHA > 0) dE += ALPHA * (gn(deg[d] + 1) - gn(deg[d]) + gn(deg[e] + 1) - gn(deg[e]));
        if (!accept(dE, greedy)) return 0;
    }
    int ext1[3], ext2[3], M[3];
    for (int m = 0; m < 3; m++) { ext1[m] = T[t1].n[vidx(t1, f[m])]; ext2[m] = T[t2].n[vidx(t2, f[m])]; }
    for (int m = 0; m < 3; m++) M[m] = newtet(d, e, f[(m + 1) % 3], f[(m + 2) % 3]);     /* M[m] misses f[m] */
    for (int m = 0; m < 3; m++) {
        T[M[m]].n[0] = ext2[m]; T[M[m]].n[1] = ext1[m]; T[M[m]].n[2] = M[(m + 1) % 3]; T[M[m]].n[3] = M[(m + 2) % 3];
        relink(ext2[m], t2, M[m]); relink(ext1[m], t1, M[m]);
    }
    killtet(t1); killtet(t2); n23++;
    for (int m = 0; m < 3; m++) push_edge_stars(M[m]);
    return 1;
}

/* 3->2 on the valence-3 edge (d,e) of tetrahedron A.  Returns 1 if done. */
static int try32(int A, int d, int e, int greedy) {
    int a = -1, b = -1;
    for (int m = 0; m < 4; m++) { int w = T[A].v[m]; if (w != d && w != e) { if (a < 0) a = w; else b = w; } }
    int B = T[A].n[vidx(A, a)], C = T[A].n[vidx(A, b)];
    int jb = nidx(B, A); if (jb < 0) die("try32: asymmetric neighbours");
    int c = T[B].v[jb];
    ntry32++;
    if (B == C || !has(C, c) || !has(C, d) || !has(C, e) || !has(C, a)) return 0;       /* not a clean 3-ring */
    /* triangle (a,b,c) must not exist yet: no tetrahedron round edge (a,b) may contain c */
    { int ring[64]; int q = edge_ring(A, a, b, ring, 64); if (q > 64) return 0; for (int m = 0; m < q; m++) if (has(ring[m], c)) return 0; }
    int f[3] = {a, b, c};
    if (greedy) {
        double dE = -fq(3);
        for (int m = 0; m < 3; m++) {
            int q = hget(f[m], f[(m + 1) % 3]); dE += fq(q + 1) - fq(q);
            int qd = hget(d, f[m]), qe = hget(e, f[m]); if (qd < 4 || qe < 4) return 0; dE += fq(qd - 1) - fq(qd) + fq(qe - 1) - fq(qe);
        }
        if (ALPHA > 0) dE += ALPHA * (gn(deg[d] - 1) - gn(deg[d]) + gn(deg[e] - 1) - gn(deg[e]));
        if (!accept(dE, greedy)) return 0;
    } else {
        for (int m = 0; m < 3; m++) if (hget(d, f[m]) < 4 || hget(e, f[m]) < 4) return 0;
    }
    int Mo[3] = {B, C, A};                                  /* Mo[m] is the old tetrahedron missing f[m]: B misses a, C misses b, A misses c */
    int extd[3], exte[3];
    for (int m = 0; m < 3; m++) { extd[m] = T[Mo[m]].n[vidx(Mo[m], d)]; exte[m] = T[Mo[m]].n[vidx(Mo[m], e)]; }
    int t1 = newtet(a, b, c, d), t2 = newtet(a, b, c, e);
    for (int m = 0; m < 3; m++) { T[t1].n[m] = exte[m]; T[t2].n[m] = extd[m]; relink(exte[m], Mo[m], t1); relink(extd[m], Mo[m], t2); }
    T[t1].n[3] = t2; T[t2].n[3] = t1;
    killtet(A); killtet(B); killtet(C); n32++;
    push_edge_stars(t1); push_edge_stars(t2);
    return 1;
}

/* put the new cell x on the link (v,w): every tetrahedron round the link is cut in two */
static int *ringbuf, *ringU, *ringL; static int ringcap;
static void bisect(int t, int v, int w, int x) {
    int q = hget(v, w);
    if (q > ringcap) { ringcap = 2 * q + 64; ringbuf = realloc(ringbuf, (size_t)ringcap * 4); ringU = realloc(ringU, (size_t)ringcap * 4); ringL = realloc(ringL, (size_t)ringcap * 4); }
    if (edge_ring(t, v, w, ringbuf, ringcap) != q) die("bisect: ring size differs from valence");
    for (int i = 0; i < q; i++) {                           /* U keeps v (w -> x), L keeps w (v -> x); same vertex slots as the old tet */
        int R = ringbuf[i], a[4], b[4];
        for (int m = 0; m < 4; m++) { int y = T[R].v[m]; a[m] = (y == w) ? x : y; b[m] = (y == v) ? x : y; }
        ringU[i] = newtet(a[0], a[1], a[2], a[3]); ringL[i] = newtet(b[0], b[1], b[2], b[3]);
    }
    for (int i = 0; i < q; i++) {
        int R = ringbuf[i], U = ringU[i], L = ringL[i];
        for (int m = 0; m < 4; m++) {
            int y = T[R].v[m], nb = T[R].n[m];
            if (y == v) { T[U].n[m] = L; T[L].n[m] = nb; relink(nb, R, L); }
            else if (y == w) { T[L].n[m] = U; T[U].n[m] = nb; relink(nb, R, U); }
            else { int k = 0; while (k < q && ringbuf[k] != nb) k++; if (k == q) die("bisect: ring neighbour not in ring"); T[U].n[m] = ringU[k]; T[L].n[m] = ringL[k]; }
        }
    }
    for (int i = 0; i < q; i++) killtet(ringbuf[i]);
    nbis++;
    for (int i = 0; i < q; i++) { push_edge_stars(ringU[i]); push_edge_stars(ringL[i]); }
}

/* R random flip attempts anywhere, Metropolis acceptance */
static void thermal(long R) {
    for (long k = 0; k < R; k++) {
        int t; do t = rndint(nTtop); while (!alive(t));
        if (rnd64() & 1) try23(t, rndint(4), 2);
        else { int e = rndint(6), a = T[t].v[EP[e][0]], b = T[t].v[EP[e][1]]; if (hget(a, b) == 3) try32(t, a, b, 2); }
    }
}

static void relax(void) {
    while (dtop) {
        int t = dstack[--dtop]; onstack[t] = 0;
        if (!alive(t)) continue;
        int done = 0;
        for (int i = 0; i < 4 && !done; i++) done = try23(t, i, 1);
        for (int e = 0; e < 6 && !done; e++) { int a = T[t].v[EP[e][0]], b = T[t].v[EP[e][1]]; if (hget(a, b) == 3) done = try32(t, a, b, 1); }
    }
}
static void drop_stack(void) { while (dtop) onstack[dstack[--dtop]] = 0; }

/* ---------- vertices ---------- */
static int *lm; static int nlm; static uint8_t *islm; static long *regcount, *regcount0; static int nreg;
static int newvertex(int parent) {
    if (nVtop == nVcap) die("vertex capacity exceeded");
    int x = nVtop++; reg[x] = reg[parent]; regcount[reg[x]]++; apos[x] = nValive; alist[nValive++] = x; deg[x] = 0; return x;
}
static void killvertex(int v, int into) {
    int p = apos[v], last = alist[--nValive]; alist[p] = last; apos[last] = p; apos[v] = -1; regcount[reg[v]]--;
    if (islm[v]) { for (int i = 0; i < nlm; i++) if (lm[i] == v) lm[i] = into; islm[v] = 0; islm[into] = 1; }
}

static int BISECT = 0; static long THERMAL = 0;
static void settle(int relaxon) {                           /* what the flips do after a birth or a death */
    if (THERMAL > 0) { drop_stack(); thermal(THERMAL); drop_stack(); }
    else if (relaxon) relax();
    else drop_stack();
}
static void birth(int v, int relaxon) {
    int c = star(v), t = sbuf[rndint(c)], x = newvertex(v);
    if (BISECT) { int w; do w = T[t].v[rndint(4)]; while (w == v); bisect(t, v, w, x); }
    else move14(t, x);
    settle(relaxon);
}
static void birth_tet(int relaxon) {
    int t; do t = rndint(nTtop); while (!alive(t));
    int x = newvertex(T[t].v[rndint(4)]);
    move14(t, x);
    settle(relaxon);
}

/* death of v by contracting edge (v,u); returns 1 on success, 0 if the link condition fails */
static int *nbv, *ringv, *sv; static int nbcap;
static int contract(int v, int u) {
    int q = hget(v, u); if (q < 3) return 0;
    if (deg[v] + 8 > nbcap) { nbcap = deg[v] * 2 + 64; nbv = realloc(nbv, (size_t)nbcap * 4); ringv = realloc(ringv, (size_t)nbcap * 8); }
    int cs = star(v);
    if (cs > 0) { sv = realloc(sv, (size_t)cs * 4); memcpy(sv, sbuf, (size_t)cs * 4); }
    /* mark neighbours of v (stamp) and ring vertices (stamp+1); ring pairs stored in ringv */
    vstamp += 2; int nring = 0;
    for (int h = 0; h < cs; h++) for (int m = 0; m < 4; m++) { int w = T[sv[h]].v[m]; if (w != v && vmark[w] < vstamp) vmark[w] = vstamp; }
    for (int h = 0; h < cs; h++) if (has(sv[h], u)) {
        int a = -1, b = -1; for (int m = 0; m < 4; m++) { int w = T[sv[h]].v[m]; if (w != v && w != u) { if (a < 0) a = w; else b = w; } }
        vmark[a] = vmark[b] = vstamp + 1; ringv[2 * nring] = a; ringv[2 * nring + 1] = b; nring++;
    }
    if (nring != q) die("contract: ring size differs from valence");
    /* (i) common neighbours of u and v must be exactly the q ring vertices */
    int cu = star(u), common = 0, bad = 0;
    int stamp2 = curstamp;                                 /* star(u) tets carry stamp2 */
    vmark[u] = vstamp;                                     /* u itself is a neighbour of v; do not count it */
    for (int h = 0; h < cu && !bad; h++) for (int m = 0; m < 4; m++) {
        int w = T[sbuf[h]].v[m]; if (w == u || w == v) continue;
        if (vmark[w] == vstamp) { bad = 1; break; }        /* neighbour of v, not on the ring, also neighbour of u */
    }
    (void)common; (void)stamp2;
    if (bad) return 0;
    /* (ii) no edge (x,y) with x,y on the ring, not a ring pair, lying in both links */
    for (int h = 0; h < cs && !bad; h++) {
        int t = sv[h]; if (has(t, u)) continue;
        int w[3], k = 0; for (int m = 0; m < 4; m++) if (T[t].v[m] != v) w[k++] = T[t].v[m];
        for (int m = 0; m < 3 && !bad; m++) {
            int x = w[m], y = w[(m + 1) % 3];
            if (vmark[x] != vstamp + 1 || vmark[y] != vstamp + 1) continue;
            int isring = 0; for (int r = 0; r < nring; r++) if ((ringv[2 * r] == x && ringv[2 * r + 1] == y) || (ringv[2 * r] == y && ringv[2 * r + 1] == x)) { isring = 1; break; }
            if (isring) continue;
            for (int g = 0; g < cu; g++) { int s = sbuf[g]; if (!has(s, v) && has(s, x) && has(s, y)) { bad = 1; break; } }
        }
    }
    if (bad) return 0;
    /* do it.  remove edge counts of the whole star of v, rewire, re-add */
    for (int h = 0; h < cs; h++) { int t = sv[h]; for (int e = 0; e < 6; e++) hadd(T[t].v[EP[e][0]], T[t].v[EP[e][1]], -1); }
    for (int h = 0; h < cs; h++) {
        int t = sv[h]; if (!has(t, u)) continue;
        int X = T[t].n[vidx(t, v)], Y = T[t].n[vidx(t, u)];
        int ix = nidx(X, t), iy = nidx(Y, t); if (ix < 0 || iy < 0) die("contract: asymmetric neighbours");
        T[X].n[ix] = Y; T[Y].n[iy] = X;
        for (int m = 0; m < 4; m++) { int w = T[t].v[m]; if (w != v) vt[w] = X; }
    }
    for (int h = 0; h < cs; h++) {
        int t = sv[h];
        if (has(t, u)) { T[t].v[0] = -1; nTalive--; if (nfree == freecap) { freecap = freecap * 2 + 1024; freeT = realloc(freeT, (size_t)freecap * 4); } freeT[nfree++] = t; continue; }
        T[t].v[vidx(t, v)] = u;
        for (int e = 0; e < 6; e++) hadd(T[t].v[EP[e][0]], T[t].v[EP[e][1]], +1);
        for (int m = 0; m < 4; m++) vt[T[t].v[m]] = t;
    }
    if (deg[v] != 0) die("contract: dead vertex still has edges");
    killvertex(v, u); ndeath++;
    for (int h = 0; h < cs; h++) if (alive(sv[h])) push_edge_stars(sv[h]);
    return 1;
}
static void death(int relaxon) {
    int v = alist[rndint(nValive)];
    for (int attempt = 0; attempt < 8; attempt++) {
        int c = star(v), t = sbuf[rndint(c)], u;
        do u = T[t].v[rndint(4)]; while (u == v);
        if (contract(v, u)) { settle(relaxon); return; }
    }
    ndeathfail++;
}

/* ---------- consistency check ---------- */
static void check(void) {
    long ntet = 0, nedge = 0, sumval = 0;
    for (int t = 0; t < nTtop; t++) if (alive(t)) {
        ntet++;
        for (int i = 0; i < 4; i++) {
            int nb = T[t].n[i]; if (nb < 0 || !alive(nb)) die("check: dead neighbour");
            int j = nidx(nb, t); if (j < 0) die("check: neighbour does not point back");
            for (int m = 0; m < 4; m++) if (m != i && !has(nb, T[t].v[m])) die("check: shared face mismatch");
            if (has(nb, T[t].v[i])) die("check: neighbour contains the opposite vertex");
            for (int m = i + 1; m < 4; m++) if (T[t].v[i] == T[t].v[m]) die("check: repeated vertex");
        }
        for (int e = 0; e < 6; e++) { int buf[2]; int q = edge_ring(t, T[t].v[EP[e][0]], T[t].v[EP[e][1]], buf, 2); if (q != hget(T[t].v[EP[e][0]], T[t].v[EP[e][1]])) die("check: valence in hash differs from ring walk"); }
    }
    for (uint64_t i = 0; i <= hmask; i++) if (hk[i]) { nedge++; sumval += hv[i]; if (hv[i] < 3) die("check: edge valence below 3"); }
    if (ntet != nTalive) die("check: tet count");
    if (sumval != 6 * ntet) die("check: sum of valences != 6 N3");
    if ((long)nValive - nedge + 2 * ntet - ntet != 0) die("check: Euler characteristic not 0");
    for (int a = 0; a < nValive; a++) { int v = alist[a]; if (!alive(vt[v]) || !has(vt[v], v)) die("check: vt broken"); int c = star(v); if (c != 2 * deg[v] - 4) die("check: vertex link is not a sphere"); }
}

/* ---------- output ---------- */
static void write_snapshot(const char *prefix, int j, double secs) {
    char fn[1024];
    int *cid = malloc((size_t)nVtop * 4);
    for (int a = 0; a < nValive; a++) cid[alist[a]] = a;
    int64_t n = nValive, m = 2 * (int64_t)hcount;
    int64_t *off = calloc(n + 1, 8); int32_t *adj = malloc((size_t)m * 4);
    for (uint64_t i = 0; i <= hmask; i++) if (hk[i]) { int a = (int)(hk[i] >> 32) - 1, b = (int)(hk[i] & 0xffffffffu) - 1; off[cid[a] + 1]++; off[cid[b] + 1]++; }
    for (int64_t i = 0; i < n; i++) off[i + 1] += off[i];
    int64_t *pos = malloc((size_t)n * 8); memcpy(pos, off, (size_t)n * 8);
    for (uint64_t i = 0; i <= hmask; i++) if (hk[i]) { int a = cid[(int)(hk[i] >> 32) - 1], b = cid[(int)(hk[i] & 0xffffffffu) - 1]; adj[pos[a]++] = b; adj[pos[b]++] = a; }
    snprintf(fn, sizeof fn, "%s_%d.vg", prefix, j); FILE *f = fopen(fn, "wb"); if (!f) die("cannot write snapshot");
    fwrite(&n, 8, 1, f); fwrite(&m, 8, 1, f); fwrite(off, 8, n + 1, f); fwrite(adj, 4, m, f); fclose(f);
    free(off); free(adj); free(pos);
    snprintf(fn, sizeof fn, "%s_%d.lm", prefix, j); f = fopen(fn, "wb"); fwrite(&nlm, 4, 1, f); for (int i = 0; i < nlm; i++) { int c = cid[lm[i]]; fwrite(&c, 4, 1, f); } fclose(f);
    /* dual graph: tetrahedra as nodes, 4 neighbours each */
    int *tid = malloc((size_t)nTtop * 4); int64_t nt = 0; for (int t = 0; t < nTtop; t++) tid[t] = alive(t) ? (int)nt++ : -1;
    int64_t md = 4 * nt; snprintf(fn, sizeof fn, "%s_%d.dg", prefix, j); f = fopen(fn, "wb");
    fwrite(&nt, 8, 1, f); fwrite(&md, 8, 1, f); for (int64_t i = 0; i <= nt; i++) { int64_t o = 4 * i; fwrite(&o, 8, 1, f); }
    for (int t = 0; t < nTtop; t++) if (alive(t)) { int32_t a[4]; for (int i = 0; i < 4; i++) a[i] = tid[T[t].n[i]]; fwrite(a, 4, 4, f); }
    fclose(f);
    snprintf(fn, sizeof fn, "%s_%d.dlm", prefix, j); f = fopen(fn, "wb"); fwrite(&nlm, 4, 1, f); for (int i = 0; i < nlm; i++) { int c = tid[vt[lm[i]]]; fwrite(&c, 4, 1, f); } fclose(f);
    free(tid); free(cid);
    /* statistics */
    long vh[16] = {0}; int vmax = 0; double E = 0, sv1 = 0, sv2 = 0;
    for (uint64_t i = 0; i <= hmask; i++) if (hk[i]) { int q = hv[i]; vh[q < 15 ? q : 15]++; if (q > vmax) vmax = q; E += fq(q); sv1 += q; sv2 += (double)q * q; }
    double vm = sv1 / hcount, vsd = sqrt(sv2 / hcount - vm * vm);
    /* growth factor of each start region (lineage counts); inv_n0 = mean of 1/(start size), for the branching-process prediction */
    double rm = 0, r2 = 0, inv = 0;
    for (int r = 0; r < nreg; r++) { double g = (double)regcount[r] / regcount0[r]; rm += g; r2 += g * g; inv += 1.0 / regcount0[r]; }
    rm /= nreg; r2 = r2 / nreg - rm * rm; inv /= nreg;
    printf("{\"j\": %d, \"N\": %d, \"N3\": %d, \"N1\": %llu, \"val_mean\": %.4f, \"val_sd\": %.4f, \"val_max\": %d, \"E_per_edge\": %.4f, \"val_hist_3to15plus\": [",
           j, nValive, nTalive, (unsigned long long)hcount, vm, vsd, vmax, E / hcount);
    for (int q = 3; q < 16; q++) printf("%ld%s", vh[q], q < 15 ? ", " : "");
    printf("], \"n14\": %ld, \"nbisect\": %ld, \"n23\": %ld, \"n32\": %ld, \"try23\": %ld, \"try32\": %ld, \"deaths\": %ld, \"death_fail\": %ld, \"region_growth_mean\": %.4f, \"region_growth_cv\": %.4f, \"region_inv_n0\": %.5f, \"secs\": %.1f}\n",
           n14, nbis, n23, n32, ntry23, ntry32, ndeath, ndeathfail, rm, sqrt(r2 > 0 ? r2 : 0) / rm, inv, secs);
    fflush(stdout);
}
/* how far from a local minimum of E is the state?  count tetrahedra that still have a lowering flip (state restored: none applied) */
static long count_available(void) { /* examined with the same tests as relax(), but without doing the move */
    long cnt = 0;
    for (int t = 0; t < nTtop; t++) if (alive(t)) {
        int found = 0;
        for (int i = 0; i < 4 && !found; i++) {
            int t2 = T[t].n[i], d = T[t].v[i], e = T[t2].v[nidx(t2, t)], f[3], k = 0;
            for (int m = 0; m < 4; m++) if (m != i) f[k++] = T[t].v[m];
            if (hget(d, e)) continue;
            double dE = fq(3); int ok = 1;
            for (int m = 0; m < 3 && ok; m++) { int q = hget(f[m], f[(m + 1) % 3]); if (q < 4) ok = 0; dE += fq(q - 1) - fq(q); int qd = hget(d, f[m]), qe = hget(e, f[m]); dE += fq(qd + 1) - fq(qd) + fq(qe + 1) - fq(qe); }
            if (ALPHA > 0) dE += ALPHA * (gn(deg[d] + 1) - gn(deg[d]) + gn(deg[e] + 1) - gn(deg[e]));
            if (ok && dE < -1e-9) found = 1;
        }
        cnt += found;
    }
    return cnt;
}

static const char *arg(int argc, char **argv, const char *key, const char *def) {
    size_t l = strlen(key);
    for (int i = 5; i < argc; i++) if (!strncmp(argv[i], key, l) && argv[i][l] == '=') return argv[i] + l + 1;
    return def;
}

int main(int argc, char **argv) {
    if (argc < 5) die("usage: pachner tets.bin regions.bin landmarks.bin outprefix key=value ...");
    const char *mode = arg(argc, argv, "mode", "poisson");
    int relaxon = atoi(arg(argc, argv, "relax", "1")), nfinal = atoi(arg(argc, argv, "nfinal", "1280000")), docheck = atoi(arg(argc, argv, "check", "0"));
    double drate = atof(arg(argc, argv, "death", "0"));
    Q0 = atof(arg(argc, argv, "q0", "5")); ALPHA = atof(arg(argc, argv, "alpha", "0")); NDEG0 = atof(arg(argc, argv, "n0", "12"));
    BISECT = !strcmp(arg(argc, argv, "birth", "insert"), "bisect"); THERMAL = atol(arg(argc, argv, "thermal", "0")); BETA = atof(arg(argc, argv, "beta", "1"));
    seed_rng(strtoull(arg(argc, argv, "seed", "11"), 0, 10));
    clock_t c0 = clock();
    /* read the start triangulation */
    FILE *f = fopen(argv[1], "rb"); if (!f) die("cannot open tets"); int32_t nv0, nt0;
    if (fread(&nv0, 4, 1, f) != 1 || fread(&nt0, 4, 1, f) != 1) die("bad tets file");
    int32_t *tv = malloc((size_t)nt0 * 16);
    if (fread(tv, 16, nt0, f) != (size_t)nt0) die("short tets file");
    fclose(f);
    long births_total = (long)((nfinal - nv0) / (1.0 - (drate < 1 ? drate : 0.99)) * 1.02) + 1000;
    nVcap = nv0 + (int)births_total; if (!strcmp(mode, "gen")) nVcap = nfinal * 2 + 16;
    vt = malloc((size_t)nVcap * 4); deg = calloc(nVcap, 4); reg = malloc((size_t)nVcap * 4); apos = malloc((size_t)nVcap * 4); alist = malloc((size_t)nVcap * 4);
    vmark = calloc(nVcap, 4); islm = calloc(nVcap, 1);
    if (!vt || !deg || !reg || !apos || !alist || !vmark || !islm) die("out of memory (vertices)");
    f = fopen(argv[2], "rb"); if (!f) die("cannot open regions"); int32_t nr; if (fread(&nr, 4, 1, f) != 1) die("bad regions"); nreg = nr;
    if (fread(reg, 4, nv0, f) != (size_t)nv0) die("short regions file");
    fclose(f);
    regcount = calloc(nreg, sizeof(long));
    f = fopen(argv[3], "rb"); if (!f) die("cannot open landmarks"); if (fread(&nlm, 4, 1, f) != 1) die("bad landmarks"); lm = malloc((size_t)nlm * 4);
    if (fread(lm, 4, nlm, f) != (size_t)nlm) die("short landmark file");
    fclose(f);
    for (int i = 0; i < nlm; i++) islm[lm[i]] = 1;
    for (int v = 0; v < nv0; v++) { apos[v] = v; alist[v] = v; regcount[reg[v]]++; }
    nVtop = nValive = nv0;
    regcount0 = malloc(nreg * sizeof(long)); memcpy(regcount0, regcount, nreg * sizeof(long));
    hinit(22); nTcap = nt0 + 16; T = malloc((size_t)nTcap * sizeof(Tet)); stampT = calloc(nTcap, 4); onstack = calloc(nTcap, 1);
    for (int t = 0; t < nt0; t++) newtet(tv[4 * t], tv[4 * t + 1], tv[4 * t + 2], tv[4 * t + 3]);
    /* neighbours by matching faces: sort (face key, tet, index) */
    { typedef struct { uint64_t k; int t, i; } FK; size_t nf = (size_t)nt0 * 4; FK *fk = malloc(nf * sizeof(FK));
      for (int t = 0; t < nt0; t++) for (int i = 0; i < 4; i++) { int w[3], k = 0; for (int m = 0; m < 4; m++) if (m != i) w[k++] = T[t].v[m];
          for (int a = 0; a < 2; a++) for (int b = 0; b < 2 - a; b++) if (w[b] > w[b + 1]) { int s = w[b]; w[b] = w[b + 1]; w[b + 1] = s; }
          fk[4 * (size_t)t + i].k = ((uint64_t)w[0] * nv0 + w[1]) * nv0 + w[2]; fk[4 * (size_t)t + i].t = t; fk[4 * (size_t)t + i].i = i; }
      int cmp(const void *a, const void *b) { uint64_t x = ((const FK *)a)->k, y = ((const FK *)b)->k; return x < y ? -1 : x > y; }
      qsort(fk, nf, sizeof(FK), cmp);
      for (size_t i = 0; i < nf; i += 2) { if (fk[i].k != fk[i + 1].k || (i + 2 < nf && fk[i + 2].k == fk[i].k)) die("start triangulation: face not shared by exactly two tets");
          T[fk[i].t].n[fk[i].i] = fk[i + 1].t; T[fk[i + 1].t].n[fk[i + 1].i] = fk[i].t; }
      free(fk); }
    free(tv);
    check();
    fprintf(stderr, "start: %d cells, %d tets, mean degree %.3f\n", nValive, nTalive, 2.0 * hcount / nValive);
    if (relaxon) { for (int t = 0; t < nTtop; t++) if (alive(t)) push(t); relax(); check(); }
    fprintf(stderr, "after start relaxation: %d tets, mean degree %.3f, flips 2->3 %ld, 3->2 %ld\n", nTalive, 2.0 * hcount / nValive, n23, n32);
    int j = 0; write_snapshot(argv[4], 0, (double)(clock() - c0) / CLOCKS_PER_SEC);
    long target = 2L * nv0;
    if (nfinal <= nv0) { if (relaxon) fprintf(stderr, "tets with a lowering 2->3 flip left: %ld of %d\n", count_available(), nTalive); return 0; }
    if (!strcmp(mode, "gen")) {
        int *order = malloc((size_t)nVcap * 4);
        while (nValive < nfinal) {
            int n = nValive; memcpy(order, alist, (size_t)n * 4);
            for (int i = n - 1; i > 0; i--) { int k = rndint(i + 1), s = order[i]; order[i] = order[k]; order[k] = s; }
            for (int i = 0; i < n; i++) birth(order[i], relaxon);
            j++; if (docheck) check(); write_snapshot(argv[4], j, (double)(clock() - c0) / CLOCKS_PER_SEC);
        }
    } else {
        int pertet = !strcmp(mode, "pertet"); double pd = drate / (1.0 + drate);
        while (nValive < nfinal) {
            if (drate > 0 && rnd01() < pd) death(relaxon);
            else if (pertet) birth_tet(relaxon);
            else birth(alist[rndint(nValive)], relaxon);
            if (nValive >= target) { j++; if (docheck) check(); write_snapshot(argv[4], j, (double)(clock() - c0) / CLOCKS_PER_SEC); target *= 2; }
        }
    }
    if (docheck) check();
    if (relaxon) fprintf(stderr, "tets with a lowering 2->3 flip left: %ld of %d\n", count_available(), nTalive);
    return 0;
}
