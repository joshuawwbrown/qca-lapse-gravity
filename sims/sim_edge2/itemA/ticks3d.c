
#include <stdint.h>
#include <stdlib.h>
void ticks(int64_t ne, int64_t nv, const int32_t *E, double *j, double *nu, double *D, const double *s, const double *w,
           double q, double damp, int n) {
    double *acc = calloc(nv, sizeof(double));
    for (int t = 0; t < n; t++) {
        for (int64_t e = 0; e < ne; e++) {
            int32_t a = E[2*e], b = E[2*e+1];
            double x = j[e] - (nu[b] - nu[a]);
            x -= q * (x + D[b] - D[a]);
            j[e] = x; acc[a] += x; acc[b] -= x;
        }
        for (int64_t v = 0; v < nv; v++) { nu[v] += -w[v]*acc[v] - s[v] - damp*nu[v]; D[v] += nu[v]; acc[v] = 0; }
    }
    free(acc);
}
