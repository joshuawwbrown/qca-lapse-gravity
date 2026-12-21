/* fronts.c -- shape of hop spheres and of wave fronts on a cell graph.
 *
 * The rules (breadth-first hops; the scattering transport rule) use only the graph.  Coordinates are read for
 * measurement: distance and direction of each cell from the source.
 *
 * Wave rule (scattering transport): each link carries one pulse per direction; a cell with d links and incoming
 * pulses a_1..a_d sends b_k = (2/d) sum_j a_j - a_k on link k; pulses move one hop per tick.  On a static graph the
 * cell potential s = (2/d) sum_j a_j then obeys  s(t+1) = (2/d) sum_nb s(t) - s(t-1),  which is iterated here
 * (selftest.py checks the equivalence).  Start: unit source at one cell, smoothed by k steps of lazy neighbour
 * averaging (phi <- phi/2 + mean of neighbours/2) until its rms half-width reaches sigma; all pulses phi/2 (zero
 * flux).  Only cells closer than (front + 6.5 sigma) are updated; the rest are below 1e-8 of the peak.
 *
 * Usage: fronts <graph> <coords.f32> key=value ...
 *   box=1  centre=x,y,z (nearest cell is the source)
 *   mode=wave  sigma=<coordinate units>  rec=4,6,8 (record when mean front radius >= rec * sigma)  maxticks=100000
 *              smooth=<k> (fixed number of smoothing steps instead of sigma; 0 = point source; then rec is in units
 *              of unit=<length>)
 *   mode=hop   rfrac=0.1,0.2,0.3 (shells whose mean radius first reaches these fractions of the box)
 *              lim=0.45 (the "largest shell inside lim*box" statistic of the critique's chk2)
 * Output: one JSON object.  Direction bins: cube map, 6 faces x K x K with K=16, equal-angle; per bin the weight,
 * weighted radius and weighted unit vector.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

enum { K = 16, NB = 6 * K * K };
static int64_t n, m, *off; static int32_t *adj;
static float (*R)[3], *rad; static double BOX = 1;
static void die(const char *s) { fprintf(stderr, "fronts: %s\n", s); exit(1); }
static const char *arg(int argc, char **argv, const char *key, const char *def) {
    size_t l = strlen(key);
    for (int i = 3; i < argc; i++) if (!strncmp(argv[i], key, l) && argv[i][l] == '=') return argv[i] + l + 1;
    return def;
}
static int parse_list(const char *s, double *out, int max) { int k = 0; while (*s && k < max) { out[k++] = strtod(s, (char **)&s); if (*s == ',') s++; } return k; }
static inline double mi(double d) { return d - BOX * rint(d / BOX); }
static inline int bin_of(const float *r) {
    double ax = fabs(r[0]), ay = fabs(r[1]), az = fabs(r[2]), u, v; int face;
    if (ax >= ay && ax >= az) { face = r[0] > 0 ? 0 : 1; u = r[1] / ax; v = r[2] / ax; }
    else if (ay >= az) { face = r[1] > 0 ? 2 : 3; u = r[0] / ay; v = r[2] / ay; }
    else { face = r[2] > 0 ? 4 : 5; u = r[0] / az; v = r[1] / az; }
    int iu = (int)((atan(u) * (4.0 / M_PI) + 1.0) * 0.5 * K), iv = (int)((atan(v) * (4.0 / M_PI) + 1.0) * 0.5 * K);
    if (iu < 0) iu = 0; if (iu >= K) iu = K - 1; if (iv < 0) iv = 0; if (iv >= K) iv = K - 1;
    return (face * K + iu) * K + iv;
}
/* symmetric 3x3 eigen-decomposition (Jacobi): A = V diag(ev) V^T */
static void eig3(double A[3][3], double ev[3], double V[3][3]) {
    double a[3][3]; memcpy(a, A, sizeof a); for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) V[i][j] = i == j;
    for (int it = 0; it < 100; it++) for (int p = 0; p < 2; p++) for (int q = p + 1; q < 3; q++) {
        if (fabs(a[p][q]) < 1e-300) continue;
        double th = 0.5 * atan2(2 * a[p][q], a[q][q] - a[p][p]), c = cos(th), s = sin(th);
        for (int k = 0; k < 3; k++) { double x = a[k][p], y = a[k][q]; a[k][p] = c * x - s * y; a[k][q] = s * x + c * y; }
        for (int k = 0; k < 3; k++) { double x = a[p][k], y = a[q][k]; a[p][k] = c * x - s * y; a[q][k] = s * x + c * y; }
        for (int k = 0; k < 3; k++) { double x = V[k][p], y = V[k][q]; V[k][p] = c * x - s * y; V[k][q] = s * x + c * y; }
    }
    for (int i = 0; i < 3; i++) ev[i] = a[i][i];
}
static void print_bins(const double *bw, const double *br, const double (*bn)[3]) {
    printf("\"bin_w\": ["); for (int b = 0; b < NB; b++) printf("%.6g%s", bw[b], b < NB - 1 ? "," : "]");
    printf(", \"bin_r\": ["); for (int b = 0; b < NB; b++) printf("%.7g%s", bw[b] > 0 ? br[b] / bw[b] : 0.0, b < NB - 1 ? "," : "]");
    printf(", \"bin_dir\": [");
    for (int b = 0; b < NB; b++) { double x = bn[b][0], y = bn[b][1], z = bn[b][2], nn = sqrt(x * x + y * y + z * z); if (nn == 0) nn = 1; printf("[%.5f,%.5f,%.5f]%s", x / nn, y / nn, z / nn, b < NB - 1 ? "," : "]"); }
}

int main(int argc, char **argv) {
    if (argc < 3) die("usage: fronts graph coords key=value ...");
    FILE *f = fopen(argv[1], "rb"); if (!f) die("cannot open graph");
    if (fread(&n, 8, 1, f) != 1 || fread(&m, 8, 1, f) != 1) die("bad graph header");
    off = malloc((size_t)(n + 1) * 8); adj = malloc((size_t)m * 4);
    if (!off || !adj || fread(off, 8, n + 1, f) != (size_t)(n + 1) || fread(adj, 4, m, f) != (size_t)m) die("short graph file");
    fclose(f);
    float (*X)[3] = malloc((size_t)n * 12);
    f = fopen(argv[2], "rb"); if (!f) die("cannot open coords"); if (fread(X, 12, n, f) != (size_t)n) die("short coords file (wrong graph?)"); fclose(f);
    BOX = atof(arg(argc, argv, "box", "1"));
    const char *mode = arg(argc, argv, "mode", "wave");
    double cpos[3]; if (parse_list(arg(argc, argv, "centre", "0.5,0.5,0.5"), cpos, 3) != 3) die("centre=x,y,z");
    int64_t src = 0; { double best = 1e300; for (int64_t i = 0; i < n; i++) { double d2 = 0; for (int c = 0; c < 3; c++) { double d = mi(X[i][c] - cpos[c]); d2 += d * d; } if (d2 < best) { best = d2; src = i; } } }

    /* breadth-first order from the source: cells within h hops are a prefix; neighbours are close in memory */
    int32_t *order = malloc((size_t)n * 4), *newid = malloc((size_t)n * 4), *hop = malloc((size_t)n * 4); memset(newid, 0xff, (size_t)n * 4);
    int64_t tail = 0, head = 0; newid[src] = 0; order[tail++] = (int32_t)src; hop[0] = 0;
    while (head < tail) { int32_t u = order[head]; int h = hop[head]; head++; for (int64_t e = off[u]; e < off[u + 1]; e++) { int32_t w = adj[e]; if (newid[w] < 0) { newid[w] = (int32_t)tail; hop[tail] = h + 1; order[tail++] = w; } } }
    if (tail != n) die("graph is not connected");
    int nlay = hop[n - 1] + 1; int64_t *lend = malloc((size_t)(nlay + 1) * 8);          /* lend[h] = number of cells within h hops */
    { int h = 0; for (int64_t i = 0; i < n; i++) { while (h < hop[i]) lend[h++] = i; } lend[nlay - 1] = n; }
    int64_t *off2 = malloc((size_t)(n + 1) * 8); int32_t *adj2 = malloc((size_t)m * 4); R = malloc((size_t)n * 12); rad = malloc((size_t)n * 4);
    if (!off2 || !adj2 || !R || !rad) die("out of memory");
    off2[0] = 0;
    for (int64_t i = 0; i < n; i++) { int32_t u = order[i]; int64_t k = off2[i]; for (int64_t e = off[u]; e < off[u + 1]; e++) adj2[k++] = newid[adj[e]]; off2[i + 1] = k;
        double r2 = 0; for (int c = 0; c < 3; c++) { double d = mi((double)X[u][c] - X[src][c]); R[i][c] = (float)d; r2 += d * d; } rad[i] = (float)sqrt(r2); }
    free(off); free(adj); free(X); free(order); free(newid); off = off2; adj = adj2;
    /* rcover[h] = smallest radius among cells MORE than h hops away */
    double *rcover = malloc((size_t)(nlay + 1) * 8);
    { rcover[nlay - 1] = 1e300; for (int h = nlay - 1; h >= 1; h--) { double mn = rcover[h]; for (int64_t i = lend[h - 1]; i < lend[h]; i++) if (rad[i] < mn) mn = rad[i]; rcover[h - 1] = mn; } }

    printf("{\"n\": %lld, \"mode\": \"%s\", \"box\": %g, \"source\": [%g, %g, %g], \"layers\": %d", (long long)n, mode, BOX, cpos[0], cpos[1], cpos[2], nlay);
    double *bw = malloc(NB * 8), *br = malloc(NB * 8); double (*bn)[3] = malloc(NB * 24);

    if (!strcmp(mode, "hop")) {
        double lim = atof(arg(argc, argv, "lim", "0.45")) * BOX, rf[16]; int nrf = parse_list(arg(argc, argv, "rfrac", "0.1,0.2,0.3"), rf, 16);
        int hmax = nlay - 1;
        for (int64_t i = 0; i < n; i++) if (fabs(R[i][0]) > lim || fabs(R[i][1]) > lim || fabs(R[i][2]) > lim) { hmax = hop[i] - 1; break; }   /* hop[] is sorted */
        printf(", \"shells\": [");
        int irf = 0, first = 1;
        for (int h = 1; h <= hmax; h++) {
            int64_t a = lend[h - 1], b = lend[h]; double sr = 0; for (int64_t i = a; i < b; i++) sr += rad[i]; sr /= (double)(b - a);
            int want = (h == hmax); const char *why = "largest inside lim";
            if (irf < nrf && sr >= rf[irf] * BOX) { want = 1; why = h == hmax ? why : "rfrac"; while (irf < nrf && sr >= rf[irf] * BOX) irf++; }
            if (!want) continue;
            /* whiten by the second moment of the ball (cells within h hops) */
            double C[3][3] = {{0}}, ev[3], V[3][3], W[3][3];
            for (int64_t i = 0; i < b; i++) for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) C[p][q] += (double)R[i][p] * R[i][q];
            for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) C[p][q] /= (double)b;
            eig3(C, ev, V);
            for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) { W[p][q] = 0; for (int k = 0; k < 3; k++) W[p][q] += V[p][k] * V[q][k] / sqrt(ev[k]); }
            double rmin = 1e300, rmax = 0, wmin = 1e300, wmax = 0; memset(bw, 0, NB * 8); memset(br, 0, NB * 8); memset(bn, 0, NB * 24);
            for (int64_t i = a; i < b; i++) {
                double r = rad[i], y[3]; for (int p = 0; p < 3; p++) y[p] = W[p][0] * R[i][0] + W[p][1] * R[i][1] + W[p][2] * R[i][2];
                double wr_ = sqrt(y[0] * y[0] + y[1] * y[1] + y[2] * y[2]);
                if (r < rmin) rmin = r; if (r > rmax) rmax = r; if (wr_ < wmin) wmin = wr_; if (wr_ > wmax) wmax = wr_;
                int bb = bin_of(R[i]); bw[bb] += 1; br[bb] += r; for (int c = 0; c < 3; c++) bn[bb][c] += R[i][c] / r;
            }
            double emax = ev[0], emin = ev[0]; for (int k = 1; k < 3; k++) { if (ev[k] > emax) emax = ev[k]; if (ev[k] < emin) emin = ev[k]; }
            printf("%s{\"h\": %d, \"why\": \"%s\", \"cells\": %lld, \"mean_r\": %.6g, \"raw_max_over_min\": %.5f, \"white_max_over_min\": %.5f, \"ball_moment_eig_ratio\": %.5f, ",
                   first ? "" : ", ", h, why, (long long)(b - a), sr, rmax / rmin, wmax / wmin, emax / emin);
            print_bins(bw, br, bn); printf("}"); first = 0;
        }
        printf("]}\n"); return 0;
    }

    /* ---------------- wave ---------------- */
    double sigma_t = atof(arg(argc, argv, "sigma", "0")), unit = atof(arg(argc, argv, "unit", "0")); int ksm = atoi(arg(argc, argv, "smooth", "-1"));
    long maxticks = atol(arg(argc, argv, "maxticks", "100000"));
    double rec[16]; int nrec = parse_list(arg(argc, argv, "rec", "4,6,8"), rec, 16);
    if (ksm < 0 && sigma_t <= 0) die("give sigma= or smooth=");
    double *s0 = calloc(n, 8), *s1 = calloc(n, 8), *idg = malloc((size_t)n * 8); if (!s0 || !s1 || !idg) die("out of memory");
    for (int64_t i = 0; i < n; i++) idg[i] = 1.0 / (double)(off[i + 1] - off[i]);
#define NACT(rneed, out) { int h_ = 0; while (h_ < nlay - 1 && rcover[h_] < (rneed)) h_++; out = lend[h_]; }
    /* smoothing */
    s0[0] = 1.0; int k = 0; double sig = 0; int64_t ncap; { double rn = sigma_t > 0 ? 6.5 * sigma_t : 1e300; NACT(rn, ncap); }
    while (ksm >= 0 ? k < ksm : sig < sigma_t) {
        int64_t na = k + 1 < nlay ? lend[k + 1] : n; if (na > ncap) na = ncap;
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < na; i++) { double a = 0; for (int64_t e = off[i]; e < off[i + 1]; e++) a += s0[adj[e]]; s1[i] = 0.5 * s0[i] + 0.5 * a * idg[i]; }
        double *t = s0; s0 = s1; s1 = t; k++;
        double w = 0, w2 = 0; for (int64_t i = 0; i < na; i++) { double d = (double)(off[i + 1] - off[i]) * s0[i]; w += d; w2 += d * (double)rad[i] * rad[i]; }
        sig = sqrt(w2 / w / 3.0);
        if (k > 2000000) die("smoothing did not reach sigma");
    }
    if (ksm >= 0 && sigma_t <= 0) sigma_t = unit > 0 ? unit : (sig > 0 ? sig : 1e-9);
    double sref = ksm >= 0 && unit > 0 ? unit : sig;         /* length that rec= is measured in */
    printf(", \"smooth_steps\": %d, \"sigma\": %.6g, \"records\": [", k, sig);
    /* start: s(0) = phi, s(1) = neighbour mean of phi (all pulses phi/2: zero flux) */
    int64_t na; { double rn = 6.5 * (sig > sref ? sig : sref) + sig; NACT(rn, na); if (ksm >= 0) { int64_t nk = k + 2 < nlay ? lend[k + 2] : n; if (nk > na) na = nk; } }
    memset(s1, 0, (size_t)n * 8);
    for (int64_t i = 0; i < na; i++) { double a = 0; for (int64_t e = off[i]; e < off[i + 1]; e++) a += s0[adj[e]]; s1[i] = a * idg[i]; }
    /* s0 = s(t-1), s1 = s(t) */
    int irec = 0; double guard = 0.47 * BOX; long tick = 1; double Rm = 0; double margin = 6.5 * (sig > sref ? sig : sref);
    for (; tick <= maxticks && irec < nrec; tick++) {
        double sw = 0, swr = 0;
        #pragma omp parallel for schedule(static) reduction(+:sw,swr)
        for (int64_t i = 0; i < na; i++) {
            double a = 0; for (int64_t e = off[i]; e < off[i + 1]; e++) a += s1[adj[e]];
            double v = 2.0 * a * idg[i] - s0[i]; s0[i] = v;
            double w = v * v * (double)(off[i + 1] - off[i]); sw += w; swr += w * rad[i];
        }
        double *t = s0; s0 = s1; s1 = t;
        Rm = swr / sw;
        { int64_t nn; NACT(Rm + margin, nn); if (nn > na) na = nn; }
        if (Rm >= rec[irec] * sref) {
            memset(bw, 0, NB * 8); memset(br, 0, NB * 8); memset(bn, 0, NB * 24);
            double M[6] = {0}, out = 0, tot = 0, r2 = 0;
            for (int64_t i = 0; i < na; i++) {
                double w = s1[i] * s1[i] * (double)(off[i + 1] - off[i]); if (w == 0) continue;
                double r = rad[i]; tot += w; r2 += w * r * r;
                if (fabs(R[i][0]) > guard || fabs(R[i][1]) > guard || fabs(R[i][2]) > guard) out += w;
                if (r > 0) { int bb = bin_of(R[i]); bw[bb] += w; br[bb] += w * r; for (int c = 0; c < 3; c++) bn[bb][c] += w * R[i][c] / r; }
                M[0] += w * R[i][0] * R[i][0]; M[1] += w * R[i][1] * R[i][1]; M[2] += w * R[i][2] * R[i][2]; M[3] += w * R[i][0] * R[i][1]; M[4] += w * R[i][0] * R[i][2]; M[5] += w * R[i][1] * R[i][2];
            }
            printf("%s{\"tick\": %ld, \"rec\": %g, \"mean_r\": %.7g, \"rms_r\": %.7g, \"energy\": %.8g, \"outside_guard_share\": %.3g, \"active_cells\": %lld, \"moment\": [%.7g,%.7g,%.7g,%.7g,%.7g,%.7g], ",
                   irec ? ", " : "", tick, rec[irec], Rm, sqrt(r2 / tot), tot, out / tot, (long long)na, M[0] / tot, M[1] / tot, M[2] / tot, M[3] / tot, M[4] / tot, M[5] / tot);
            print_bins(bw, br, bn); printf("}"); irec++;
        }
        if (na == n && Rm > 0.5 * BOX) break;
    }
    printf("], \"ticks\": %ld}\n", tick);
    return 0;
}
