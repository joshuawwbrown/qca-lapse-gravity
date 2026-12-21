/* Regular torus NX x NY, two components (p1, p2) per cell, site-dependent coin angle th[i] (i = y*NX + x).
   One tick (rightmost first):  Sy C Sy C G2y  Sx C Sx C G2x      (sim_wilson_y placement B; rho = 0 switches a gadget off)
     C   = diag(e^{-i th}, e^{+i th})
     Sx  : a = p1 + p2 moves +1 in x, b = p1 - p2 moves -1;      Sy : a = p1 - i p2 moves +1 in y, b = p1 + i p2 moves -1
     G2x = (Lm R Lp R^-1)(Lp R Lm R^-1), R = diag(e^{i rho}, e^{-i rho}), Lp: a(x) <- a(x-1) (b stays), Lm: a(x) <- a(x+1)    (sim_wilson/w_td.py)
     G2y = (c + i s Bup) Rm (c + i s Bdn) Rm in the y-mover basis, Rm = c - i s (a <-> b in a cell),
           Bup: swap a(y+1) <-> b(y),  Bdn: swap b(y+1) <-> a(y)                                                              (sim_wilson_y/y_mesh.py)
   gcc -O3 -march=native -shared -fPIC -o libwalk2d.so walk2d.c -lm */
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef double complex cplx;

static void coin(long n, cplx *p1, cplx *p2, const cplx *e) { for (long i = 0; i < n; i++) { p1[i] *= e[i]; p2[i] *= conj(e[i]); } }

static void shift_x(long NX, long NY, cplx *p1, cplx *p2, cplx *w1, cplx *w2, int do_b, int dir)
{   /* a(x) <- a(x - dir); if do_b: b(x) <- b(x + dir), else b stays */
    for (long y = 0; y < NY; y++) {
        const cplx *q1 = p1 + y*NX, *q2 = p2 + y*NX; cplx *o1 = w1 + y*NX, *o2 = w2 + y*NX;
        for (long x = 0; x < NX; x++) {
            long xa = x - dir; if (xa < 0) xa += NX; if (xa >= NX) xa -= NX;
            long xb = do_b ? x + dir : x; if (xb < 0) xb += NX; if (xb >= NX) xb -= NX;
            cplx a = q1[xa] + q2[xa], b = q1[xb] - q2[xb];
            o1[x] = 0.5*(a + b); o2[x] = 0.5*(a - b);
        }
    }
    memcpy(p1, w1, sizeof(cplx)*NX*NY); memcpy(p2, w2, sizeof(cplx)*NX*NY);
}

static void shift_y(long NX, long NY, cplx *p1, cplx *p2, cplx *w1, cplx *w2)
{   /* a = p1 - i p2: a(y) <- a(y-1);  b = p1 + i p2: b(y) <- b(y+1) */
    for (long y = 0; y < NY; y++) {
        long yd = y == 0 ? NY - 1 : y - 1, yu = y == NY - 1 ? 0 : y + 1;
        const cplx *d1 = p1 + yd*NX, *d2 = p2 + yd*NX, *u1 = p1 + yu*NX, *u2 = p2 + yu*NX; cplx *o1 = w1 + y*NX, *o2 = w2 + y*NX;
        for (long x = 0; x < NX; x++) {
            cplx a = d1[x] - I*d2[x], b = u1[x] + I*u2[x];
            o1[x] = 0.5*(a + b); o2[x] = 0.5*I*(a - b);
        }
    }
    memcpy(p1, w1, sizeof(cplx)*NX*NY); memcpy(p2, w2, sizeof(cplx)*NX*NY);
}

static void gadget_x(long NX, long NY, cplx *p1, cplx *p2, cplx *w1, cplx *w2, double rho)
{
    const cplx e = cexp(I*rho), ec = cexp(-I*rho);
    long n = NX*NY;
    for (int pass = 0; pass < 2; pass++) {
        int d1 = pass == 0 ? 1 : -1;
        for (long i = 0; i < n; i++) { p1[i] *= ec; p2[i] *= e; }
        shift_x(NX, NY, p1, p2, w1, w2, 0, d1);
        for (long i = 0; i < n; i++) { p1[i] *= e; p2[i] *= ec; }
        shift_x(NX, NY, p1, p2, w1, w2, 0, -d1);
    }
}

static void gadget_y(long NX, long NY, cplx *p1, cplx *p2, cplx *A, cplx *B, double rho)
{
    const double c = cos(rho), s = sin(rho);
    long n = NX*NY;
    for (long i = 0; i < n; i++) { A[i] = p1[i] - I*p2[i]; B[i] = p1[i] + I*p2[i]; }          /* y movers */
    for (int pass = 0; pass < 2; pass++) {
        for (long i = 0; i < n; i++) { cplx a = A[i], b = B[i]; A[i] = c*a - I*s*b; B[i] = c*b - I*s*a; }      /* Rm */
        if (pass == 0) {            /* Bdn: a(y) <-> b(y+1) */
            for (long y = 0; y < NY; y++) { long yu = y == NY - 1 ? 0 : y + 1;
                for (long x = 0; x < NX; x++) { cplx a = A[y*NX + x], b = B[yu*NX + x]; A[y*NX + x] = c*a + I*s*b; B[yu*NX + x] = c*b + I*s*a; } }
        } else {                    /* Bup: a(y+1) <-> b(y) */
            for (long y = 0; y < NY; y++) { long yu = y == NY - 1 ? 0 : y + 1;
                for (long x = 0; x < NX; x++) { cplx a = A[yu*NX + x], b = B[y*NX + x]; A[yu*NX + x] = c*a + I*s*b; B[y*NX + x] = c*b + I*s*a; } }
        }
    }
    for (long i = 0; i < n; i++) { cplx a = A[i], b = B[i]; p1[i] = 0.5*(a + b); p2[i] = 0.5*I*(a - b); }
}

void walk2d_run(long NX, long NY, long T, const double *th, double rx, double ry, cplx *p1, cplx *p2)
{
    long n = NX*NY;
    cplx *w1 = malloc(sizeof(cplx)*n), *w2 = malloc(sizeof(cplx)*n), *e = malloc(sizeof(cplx)*n);
    for (long i = 0; i < n; i++) e[i] = cexp(-I*th[i]);
    for (long t = 0; t < T; t++) {
        if (rx != 0.0) gadget_x(NX, NY, p1, p2, w1, w2, rx);
        coin(n, p1, p2, e); shift_x(NX, NY, p1, p2, w1, w2, 1, 1);
        coin(n, p1, p2, e); shift_x(NX, NY, p1, p2, w1, w2, 1, 1);
        if (ry != 0.0) gadget_y(NX, NY, p1, p2, w1, w2, ry);
        coin(n, p1, p2, e); shift_y(NX, NY, p1, p2, w1, w2);
        coin(n, p1, p2, e); shift_y(NX, NY, p1, p2, w1, w2);
    }
    free(w1); free(w2); free(e);
}
