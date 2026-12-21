/* Test A kernel: 1D coin walk on a ring.  Two amplitudes per cell (right mover R, left mover L).
 * One tick:  r = c R + i s L,  l = i s R + c L  with (c, s) = (cos, sin) of the cell's coin angle,  then R moves +1, L moves -1.
 *   walk_static : coin angle th[j] fixed in time (exact rule, or an angle rounded beforehand to a multiple of eps).
 *   walk_carry  : coin angle = eps * (base[j] + carry), where the cell adds its 64-bit fraction frac[j] to a 64-bit accumulator
 *                 acc[j] every tick and carry = 1 on overflow (Bresenham / DDA error diffusion, exact integer arithmetic).
 * gcc -O3 -shared -fPIC */
#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void shift(double complex *R, double complex *L, double complex *r, double complex *l, long N)
{
    memcpy(R + 1, r, (N - 1)*sizeof(double complex)); R[0] = r[N - 1];
    memcpy(L, l + 1, (N - 1)*sizeof(double complex)); L[N - 1] = l[0];
}

void walk_static(double complex *R, double complex *L, long N, long T, const double *th)
{
    double *c = malloc(N*sizeof(double)), *s = malloc(N*sizeof(double));
    double complex *r = malloc(N*sizeof(double complex)), *l = malloc(N*sizeof(double complex));
    for (long j = 0; j < N; j++) { c[j] = cos(th[j]); s[j] = sin(th[j]); }
    for (long t = 0; t < T; t++) {
        for (long j = 0; j < N; j++) {
            r[j] = c[j]*R[j] + I*s[j]*L[j];
            l[j] = I*s[j]*R[j] + c[j]*L[j];
        }
        shift(R, L, r, l, N);
    }
    free(c); free(s); free(r); free(l);
}

void walk_carry(double complex *R, double complex *L, long N, long T, const double *base, const uint64_t *frac, uint64_t *acc, double eps)
{
    double *c0 = malloc(N*sizeof(double)), *s0 = malloc(N*sizeof(double)), *c1 = malloc(N*sizeof(double)), *s1 = malloc(N*sizeof(double));
    double complex *r = malloc(N*sizeof(double complex)), *l = malloc(N*sizeof(double complex));
    for (long j = 0; j < N; j++) {
        c0[j] = cos(eps*base[j]); s0[j] = sin(eps*base[j]);
        c1[j] = cos(eps*(base[j] + 1.0)); s1[j] = sin(eps*(base[j] + 1.0));
    }
    for (long t = 0; t < T; t++) {
        for (long j = 0; j < N; j++) {
            uint64_t a = acc[j] + frac[j];
            int carry = a < acc[j];
            acc[j] = a;
            double c = carry ? c1[j] : c0[j], s = carry ? s1[j] : s0[j];
            r[j] = c*R[j] + I*s*L[j];
            l[j] = I*s*R[j] + c*L[j];
        }
        shift(R, L, r, l, N);
    }
    free(c0); free(s0); free(c1); free(s1); free(r); free(l);
}
