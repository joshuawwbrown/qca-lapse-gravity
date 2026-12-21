/* Plan S (splice smoothness): the split-step walk of sim_tenflow/mesh.c (x, x, y, y per tick; coin phase th before every shift)
   on a mesh given by link arrays.  Base step: a cell with no lower neighbour turns its down-mover into its up-mover.
   Splice blocks: after each y substep, block k replaces its slots (na[children 0..M], nb[parents 0..M-1]) by a real sparse
   matrix (CSR, built in s_lib.py) times those slots.  Same arithmetic as mesh.c's dense 'yd' blocks, any block size.
   gcc -O3 -march=native -fcx-limited-range -shared -fPIC -o libsplice.so splice.c */
#include <complex.h>
#include <math.h>
#include <stdlib.h>
typedef double complex cplx;

void splice_run(long tot, long T, double th, cplx *p1, cplx *p2,
                const long *left, const long *right, const long *down, const long *up,
                long nblk, long bs, long nc, const long *blk_idx,
                const long *rowptr, const long *colidx, const double *vals,   /* one CSR matrix (bs x bs) shared by all blocks */
                cplx *wa, cplx *wb)
{
    const cplx e = cexp(-I*th), ec = cexp(I*th);
    cplx *A = wa, *B = wb, *nA = p1, *nB = p2, *tmp;
    cplx *z = (cplx *)malloc(sizeof(cplx)*(bs > 0 ? bs : 1)), *o = (cplx *)malloc(sizeof(cplx)*(bs > 0 ? bs : 1));
    for (long i = 0; i < tot; i++) { A[i] = p1[i] + p2[i]; B[i] = p1[i] - p2[i]; }
    cplx kp = 1.0;
    for (long t = 0; t < T; t++) {
        for (int rep = 0; rep < 2; rep++) {                 /* x substeps: a = p1 + p2 moves +1, b = p1 - p2 moves -1 */
            const cplx ca = 0.5*(e + ec*kp), cb = 0.5*(e - ec*kp);
            for (long i = 0; i < tot; i++) {
                long l = left[i], r = right[i];
                nA[i] = ca*A[l] + cb*B[l];
                nB[i] = cb*A[r] + ca*B[r];
            }
            tmp = A; A = nA; nA = tmp; tmp = B; B = nB; nB = tmp;
            kp = 1.0;
        }
        for (int rep = 0; rep < 2; rep++) {                 /* y substeps: a = p1 - i p2 moves up, b = p1 + i p2 moves down */
            const cplx ca = 0.5*(e - I*ec*kp), cb = 0.5*(e + I*ec*kp);
            for (long i = 0; i < tot; i++) {
                long d = down[i], u = up[i];
                nA[i] = d >= 0 ? ca*A[d] + cb*B[d] : cb*A[i] + ca*B[i];
                nB[i] = u >= 0 ? cb*A[u] + ca*B[u] : ca*A[i] + cb*B[i];
            }
            for (long k = 0; k < nblk; k++) {
                const long *ix = blk_idx + k*bs;
                for (long r = 0; r < bs; r++) z[r] = r < nc ? nA[ix[r]] : nB[ix[r]];
                for (long r = 0; r < bs; r++) {
                    cplx acc = 0;
                    for (long m = rowptr[r]; m < rowptr[r + 1]; m++) acc += vals[m]*z[colidx[m]];
                    o[r] = acc;
                }
                for (long r = 0; r < bs; r++) { if (r < nc) nA[ix[r]] = o[r]; else nB[ix[r]] = o[r]; }
            }
            tmp = A; A = nA; nA = tmp; tmp = B; B = nB; nB = tmp;
            kp = I;
        }
    }
    for (long i = 0; i < tot; i++) { cplx a = A[i], b = B[i]; p1[i] = 0.5*(a + b); p2[i] = 0.5*kp*(a - b); }
    free(z); free(o);
}
