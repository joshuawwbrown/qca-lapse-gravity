/* Test B kernels (gcc -O3 -fopenmp -shared -fPIC).
 * walk_static : 1D coin walk on a ring, fixed coin angles th[j]   (r = c R + i s L, l = i s R + c L; R moves +1, L moves -1)
 * walk_switch : the same with angle thA[j] while t < arr[j] and thB[j] from tick arr[j] on (a field change spreading as a front; t counts from t0)
 * twobody     : two particles on the same ring, joint amplitude psi[cs][cp][xs][xp] (source mover, test-mass mover, source cell, test-mass cell).
 *               Source coin angle ms (free).  Test-mass coin angle thp[(xp - xs) mod N] (the source's field enters the test mass's coin angle only).
 */
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef double complex cx;

static void shift(cx *R, cx *L, cx *r, cx *l, long N)
{
    memcpy(R + 1, r, (N - 1)*sizeof(cx)); R[0] = r[N - 1];
    memcpy(L, l + 1, (N - 1)*sizeof(cx)); L[N - 1] = l[0];
}

void walk_static(cx *R, cx *L, long N, long T, const double *th)
{
    double *c = malloc(N*sizeof(double)), *s = malloc(N*sizeof(double));
    cx *r = malloc(N*sizeof(cx)), *l = malloc(N*sizeof(cx));
    for (long j = 0; j < N; j++) { c[j] = cos(th[j]); s[j] = sin(th[j]); }
    for (long t = 0; t < T; t++) {
        for (long j = 0; j < N; j++) { r[j] = c[j]*R[j] + I*s[j]*L[j]; l[j] = I*s[j]*R[j] + c[j]*L[j]; }
        shift(R, L, r, l, N);
    }
    free(c); free(s); free(r); free(l);
}

void walk_switch(cx *R, cx *L, long N, long T, long t0, const double *thA, const double *thB, const long *arr)
{
    double *cA = malloc(N*sizeof(double)), *sA = malloc(N*sizeof(double)), *cB = malloc(N*sizeof(double)), *sB = malloc(N*sizeof(double));
    cx *r = malloc(N*sizeof(cx)), *l = malloc(N*sizeof(cx));
    for (long j = 0; j < N; j++) { cA[j] = cos(thA[j]); sA[j] = sin(thA[j]); cB[j] = cos(thB[j]); sB[j] = sin(thB[j]); }
    for (long t = t0; t < t0 + T; t++) {
        for (long j = 0; j < N; j++) {
            double c = t >= arr[j] ? cB[j] : cA[j], s = t >= arr[j] ? sB[j] : sA[j];
            r[j] = c*R[j] + I*s*L[j]; l[j] = I*s*R[j] + c*L[j];
        }
        shift(R, L, r, l, N);
    }
    free(cA); free(sA); free(cB); free(sB); free(r); free(l);
}

#define IDX(cs, cp, xs, xp) ((((cs)*2 + (cp))*N + (xs))*N + (xp))
void twobody(cx *psi, long N, long T, double ms, const double *thp)
{
    cx *buf = malloc(4*N*N*sizeof(cx));
    double cs_ = cos(ms), ss_ = sin(ms);
    double *cp_ = malloc(N*sizeof(double)), *sp_ = malloc(N*sizeof(double));
    for (long d = 0; d < N; d++) { cp_[d] = cos(thp[d]); sp_[d] = sin(thp[d]); }
    for (long t = 0; t < T; t++) {
        #pragma omp parallel for schedule(static)
        for (long xs = 0; xs < N; xs++) {
            long xs_p = (xs + 1) % N, xs_m = (xs + N - 1) % N;
            for (long xp = 0; xp < N; xp++) {
                long d = (xp - xs + N) % N, xp_p = (xp + 1) % N, xp_m = (xp + N - 1) % N;
                cx a00 = psi[IDX(0, 0, xs, xp)], a01 = psi[IDX(0, 1, xs, xp)], a10 = psi[IDX(1, 0, xs, xp)], a11 = psi[IDX(1, 1, xs, xp)];
                /* source coin (mixes cs) */
                cx b00 = cs_*a00 + I*ss_*a10, b10 = I*ss_*a00 + cs_*a10, b01 = cs_*a01 + I*ss_*a11, b11 = I*ss_*a01 + cs_*a11;
                /* test-mass coin (mixes cp), angle set by the distance to the source */
                double c = cp_[d], s = sp_[d];
                cx e00 = c*b00 + I*s*b01, e01 = I*s*b00 + c*b01, e10 = c*b10 + I*s*b11, e11 = I*s*b10 + c*b11;
                buf[IDX(0, 0, xs_p, xp_p)] = e00; buf[IDX(0, 1, xs_p, xp_m)] = e01;
                buf[IDX(1, 0, xs_m, xp_p)] = e10; buf[IDX(1, 1, xs_m, xp_m)] = e11;
            }
        }
        memcpy(psi, buf, 4*N*N*sizeof(cx));
    }
    free(buf); free(cp_); free(sp_);
}
