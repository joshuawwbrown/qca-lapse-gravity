/* Plan M: split-step walk (x, x, y, y per tick; coin phase th before every shift) on a mesh given by link arrays.
   Base step = the critique scratch's (chk_mesh2.py): a cell with no lower neighbour turns its down-mover into its up-mover.
   Local start rules are 2x2 / 3x3 unitaries applied to the shifted slots:
     y3   (c1, cs, p):        Y junction.  (na[c1], na[cs], nb[p]) -> (A/r2 + (B - S)/2, A/r2 - (B - S)/2, (B + S)/r2), A = na[c1], S = na[cs], B = nb[p]
     yr   (upper, lower; c, s): partial reflector on a column link: (na[upper], nb[lower]) -> (c na + s nb, -s na + c nb)
     yd   POST-HOC (added after the registered runs): dense real block on (na[children 0..M], nb[parents 0..M-1]), rule 'W' (wide splice)
     xr   (I, R, L; c, s):    fractional cell I (all-pass side slot): right-movers (ar[I], ar[R]) -> (s ar[I] - c ar[R], c ar[I] + s ar[R]),
                              left-movers (bl[I], bl[L]) likewise.
   gcc -O2 -shared -fPIC -o libmesh.so mesh.c */
#include <complex.h>
#include <math.h>
typedef double complex cplx;

void mesh_run(long tot, long T, double th, cplx *p1, cplx *p2,
              const long *left, const long *right, const long *down, const long *up,
              long n3, const long *y3,
              long nyr, const long *yr_idx, const double *yr_cs,
              long nxr, const long *xr_idx, const double *xr_cs,
              long nblk, long bs, const long *yd_idx, const double *yd_mat,
              cplx *wa, cplx *wb)
{
    /* state kept as the shifted slots (A, B) of the last substep: p1 = (A + B)/2, p2 = kp (A - B)/2, kp = 1 after an x substep,
       i after a y substep; one pass per substep.  p1, p2 are used as the second buffer and hold the state again on return. */
    const cplx e = cexp(-I*th), ec = cexp(I*th);
    const double r2 = 1.0/sqrt(2.0);
    cplx *A = wa, *B = wb, *nA = p1, *nB = p2, *tmp;
    for (long i = 0; i < tot; i++) { A[i] = p1[i] + p2[i]; B[i] = p1[i] - p2[i]; }
    cplx kp = 1.0;
    for (long t = 0; t < T; t++) {
        for (int rep = 0; rep < 2; rep++) {                 /* x substeps: a = p1 + p2 moves +1, b = p1 - p2 moves -1 */
            const cplx ca = 0.5*(e + ec*kp), cb = 0.5*(e - ec*kp);      /* a = e p1 + ec p2 = ca A + cb B;  b = e p1 - ec p2 = cb A + ca B */
            for (long i = 0; i < tot; i++) {
                long l = left[i], r = right[i];
                nA[i] = ca*A[l] + cb*B[l];
                nB[i] = cb*A[r] + ca*B[r];
            }
            for (long k = 0; k < nxr; k++) {
                long ci = xr_idx[3*k], cr = xr_idx[3*k + 1], cl = xr_idx[3*k + 2];
                double c = xr_cs[2*k], s = xr_cs[2*k + 1];
                cplx u = nA[ci], v = nA[cr];
                nA[ci] = s*u - c*v; nA[cr] = c*u + s*v;
                u = nB[ci]; v = nB[cl];
                nB[ci] = s*u - c*v; nB[cl] = c*u + s*v;
            }
            tmp = A; A = nA; nA = tmp; tmp = B; B = nB; nB = tmp;
            kp = 1.0;
        }
        for (int rep = 0; rep < 2; rep++) {                 /* y substeps: a = p1 - i p2 moves up, b = p1 + i p2 moves down */
            const cplx ca = 0.5*(e - I*ec*kp), cb = 0.5*(e + I*ec*kp);  /* a = e p1 - i ec p2 = ca A + cb B;  b = cb A + ca B */
            for (long i = 0; i < tot; i++) {
                long d = down[i], u = up[i];
                nA[i] = d >= 0 ? ca*A[d] + cb*B[d] : cb*A[i] + ca*B[i];
                nB[i] = u >= 0 ? cb*A[u] + ca*B[u] : ca*A[i] + cb*B[i];
            }
            for (long k = 0; k < n3; k++) {
                long c1 = y3[3*k], cs = y3[3*k + 1], p = y3[3*k + 2];
                cplx a1 = nA[c1], S = nA[cs], Bq = nB[p];
                nA[c1] = r2*a1 + 0.5*(Bq - S); nA[cs] = r2*a1 - 0.5*(Bq - S); nB[p] = r2*(Bq + S);
            }
            for (long k = 0; k < nyr; k++) {
                long iu = yr_idx[2*k], il = yr_idx[2*k + 1];
                double c = yr_cs[2*k], s = yr_cs[2*k + 1];
                cplx u = nA[iu], v = nB[il];
                nA[iu] = c*u + s*v; nB[il] = -s*u + c*v;
            }
            for (long k = 0; k < nblk; k++) {
                const long *ix = yd_idx + k*bs;
                const double *m = yd_mat + k*bs*bs;
                long nc = (bs + 1)/2;                       /* children: slots of nA; parents: slots of nB */
                cplx z[129], o[129];
                for (long r = 0; r < bs; r++) z[r] = r < nc ? nA[ix[r]] : nB[ix[r]];
                for (long r = 0; r < bs; r++) { cplx acc = 0; for (long c2 = 0; c2 < bs; c2++) acc += m[r*bs + c2]*z[c2]; o[r] = acc; }
                for (long r = 0; r < bs; r++) { if (r < nc) nA[ix[r]] = o[r]; else nB[ix[r]] = o[r]; }
            }
            tmp = A; A = nA; nA = tmp; tmp = B; B = nB; nB = tmp;
            kp = I;
        }
    }
    /* back to (p1, p2); after an even number of substeps (A, B) is (wa, wb) again */
    for (long i = 0; i < tot; i++) { cplx a = A[i], b = B[i]; p1[i] = 0.5*(a + b); p2[i] = 0.5*kp*(a - b); }
}
