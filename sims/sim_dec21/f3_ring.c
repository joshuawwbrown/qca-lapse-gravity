/* f3_ring.c -- item F3: one walker on a ring of n1 = N + 1 slots, slot j0 is the new cell.
 * Tick (first applied first), identical to bandlib.Tick('c1', ...):
 *     [Ri, La+, Rr, La-, Ri, La-, Rr, La+]  (gadget; skipped if axis = 0),  C, Sx, C, Sx, C, C
 * C = exp(-i th sigma_x), R = exp(-i rho sigma_x) (axis 1, 'wilson') or exp(-i rho sigma_y) (axis 2, 'twisted'),
 * La+- moves component a by +-1 cell, Sx moves a by +1 and b by -1.
 * Every shift through the new cell is  shift_A o Q:  Q (2x2, row-major, one per tick) acts on (neighbour the amplitude comes from,
 * new slot), then the ring WITHOUT the new slot is shifted and the new slot keeps its content.  Q = swap gives the ring with the slot
 * linked in; Q = 1 the ring without it.  The caller chooses Q(t): see f3_ring.py. */
#include <complex.h>
#include <math.h>
#include <string.h>

typedef double complex cplx;

static void rotate(cplx *a, cplx *b, long n, cplx m00, cplx m01, cplx m10, cplx m11) {
    for (long i = 0; i < n; i++) {
        cplx u = a[i], v = b[i];
        a[i] = m00 * u + m01 * v;
        b[i] = m10 * u + m11 * v;
    }
}

static void shift(cplx *x, long n1, long j0, int d, const cplx *Q) {
    long nb = d > 0 ? j0 - 1 : j0 + 1;
    cplx u = x[nb], v = x[j0];
    x[nb] = Q[0] * u + Q[1] * v;
    x[j0] = Q[2] * u + Q[3] * v;
    cplx sp = x[j0];
    if (d > 0) {                      /* new[i] = old[i - 1] on the whole ring, then undo the step through the new slot */
        cplx last = x[n1 - 1];
        memmove(x + 1, x, (size_t)(n1 - 1) * sizeof(cplx));
        x[0] = last;
        x[j0 + 1] = x[j0];
    } else {
        cplx first = x[0];
        memmove(x, x + 1, (size_t)(n1 - 1) * sizeof(cplx));
        x[n1 - 1] = first;
        x[j0 - 1] = x[j0];
    }
    x[j0] = sp;
}

void f3_run(cplx *a, cplx *b, long n1, long j0, long nticks, const cplx *Q, int axis, double rho, double th) {
    double c = cos(th), s = sin(th), cr = cos(rho), sr = sin(rho);
    cplx C00 = c, C01 = -I * s;
    cplx Ri00, Ri01, Ri10, Rr01, Rr10;
    if (axis == 1) { Ri00 = cr; Ri01 = -I * sr; Ri10 = -I * sr; Rr01 = I * sr; Rr10 = I * sr; }
    else           { Ri00 = cr; Ri01 = -sr;     Ri10 = sr;      Rr01 = sr;     Rr10 = -sr; }
    for (long t = 0; t < nticks; t++) {
        const cplx *q = Q + 4 * t;
        if (axis) {
            rotate(a, b, n1, Ri00, Ri01, Ri10, Ri00);  shift(a, n1, j0, +1, q);
            rotate(a, b, n1, Ri00, Rr01, Rr10, Ri00);  shift(a, n1, j0, -1, q);
            rotate(a, b, n1, Ri00, Ri01, Ri10, Ri00);  shift(a, n1, j0, -1, q);
            rotate(a, b, n1, Ri00, Rr01, Rr10, Ri00);  shift(a, n1, j0, +1, q);
        }
        rotate(a, b, n1, C00, C01, C01, C00);
        shift(a, n1, j0, +1, q);  shift(b, n1, j0, -1, q);
        rotate(a, b, n1, C00, C01, C01, C00);
        shift(a, n1, j0, +1, q);  shift(b, n1, j0, -1, q);
        rotate(a, b, n1, C00, C01, C01, C00);
        rotate(a, b, n1, C00, C01, C01, C00);
    }
}
