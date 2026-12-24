/* Two-sided value iteration for the two-attack energy duel, written from the rules in PREREGISTRATION.md.
 * State (n,m), 0<=n,m<=M.  V = value for player 1 with win=+1, loss=-1, endless play=0.
 * Actions 0 Charge, 1 Weak attack (cost 1), 2 Top attack (cost c_i), 3 counter Weak, 4 counter Top (cost d_i,
 * available only when the opponent can afford the named attack).
 * hi starts at +1 and lo at -1 off the diagonal of trivial states; both are updated in place by the monotone
 * one-round operator T.  The value v satisfies v=Tv and -1<=v<=1, hence lo<=v<=hi after every update.
 * hi is updated with max_i (A y)_i (an upper bound of val A for whatever y the simplex returns) and lo with
 * min_j (x A)_j, so simplex inaccuracy can only widen the bracket. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define WIN 1e9
typedef struct { int M, c1, d1, c2, d2; } G;

static int acts(int n, int m, int c, int d, int copp, int *a) {
  int k = 0; a[k++] = 0;
  if (n >= 1) a[k++] = 1;
  if (n >= c) a[k++] = 2;
  if (n >= d && m >= 1) a[k++] = 3;
  if (n >= d && m >= copp) a[k++] = 4;
  return k;
}
static int cost(int a, int c, int d) { return a == 0 ? -1 : a == 1 ? 1 : a == 2 ? c : d; }
/* +1: a beats b outright, -1: b beats a, 0: play goes on */
static int outcome(int a, int b) {
  int Aa = (a == 1 || a == 2), Ab = (b == 1 || b == 2);
  if (Aa && Ab) return a > b ? 1 : a < b ? -1 : 0;
  if (Aa) return b == a + 2 ? 0 : 1;
  if (Ab) return a == b + 2 ? 0 : -1;
  return 0;
}
static void build(const G *g, const double *V, int n, int m, double A[5][5], int *I, int *J, int *ri, int *rj) {
  int M = g->M, w = M + 1, k = acts(n, m, g->c1, g->d1, g->c2, I), l = acts(m, n, g->c2, g->d2, g->c1, J);
  for (int i = 0; i < k; i++) for (int j = 0; j < l; j++) {
    int o = outcome(I[i], J[j]);
    if (o) { A[i][j] = o; continue; }
    int n2 = n - cost(I[i], g->c1, g->d1), m2 = m - cost(J[j], g->c2, g->d2);
    if (n2 > M) n2 = M; if (m2 > M) m2 = M;
    A[i][j] = V[n2 * w + m2];
  }
  *ri = k; *rj = l;
}
/* Simplex (Bland) on max sum q, (A+3) q <= 1, q>=0.  Returns bounds lb=min_j xA, ub=max_i Ay for the x,y found. */
static void mgame0(double A[5][5], int k, int l, double *x, double *y, double *lb, double *ub) {
  double T[6][11]; int bas[5], N = l + k;
  for (int i = 0; i < k; i++) {
    for (int j = 0; j < l; j++) T[i][j] = A[i][j] + 3.0;
    for (int j = 0; j < k; j++) T[i][l + j] = (i == j);
    T[i][N] = 1; bas[i] = l + i;
  }
  for (int j = 0; j <= N; j++) T[k][j] = j < l ? -1 : 0;
  for (int it = 0; it < 500; it++) {
    int e = -1;
    if (it < 30) { double b = -1e-13; for (int j = 0; j < N; j++) if (T[k][j] < b) { b = T[k][j]; e = j; } }
    else for (int j = 0; j < N; j++) if (T[k][j] < -1e-13) { e = j; break; }
    if (e < 0) break;
    int r = -1; double br = 0;
    for (int i = 0; i < k; i++) if (T[i][e] > 1e-12) {
      double q = T[i][N] / T[i][e];
      if (r < 0 || q < br - 1e-15 || (q <= br + 1e-15 && bas[i] < bas[r])) { r = i; br = q; }
    }
    if (r < 0) break;
    double p = 1 / T[r][e];
    for (int j = 0; j <= N; j++) T[r][j] *= p;
    for (int i = 0; i <= k; i++) if (i != r && T[i][e] != 0) { double f = T[i][e]; for (int j = 0; j <= N; j++) T[i][j] -= f * T[r][j]; }
    bas[r] = e;
  }
  double sx = 0, sy = 0;
  for (int j = 0; j < l; j++) y[j] = 0;
  for (int i = 0; i < k; i++) if (bas[i] < l) y[bas[i]] = fmax(T[i][N], 0);
  for (int i = 0; i < k; i++) { x[i] = fmax(T[k][l + i], 0); sx += x[i]; }
  for (int j = 0; j < l; j++) sy += y[j];
  for (int i = 0; i < k; i++) x[i] /= sx;
  for (int j = 0; j < l; j++) y[j] /= sy;
  *lb = 9; *ub = -9;
  for (int j = 0; j < l; j++) { double s = 0; for (int i = 0; i < k; i++) s += x[i] * A[i][j]; if (s < *lb) *lb = s; }
  for (int i = 0; i < k; i++) { double s = 0; for (int j = 0; j < l; j++) s += A[i][j] * y[j]; if (s > *ub) *ub = s; }
}
/* Solve A' z = 1-type equaliser: find weights p on set R (size r) making sum_i p_i B[i][j] equal over j in C. */
static int equal(double A[5][5], const int *R, const int *C, int r, int tr, double *p) {
  double S[6][7]; int N = r + 1;
  for (int a = 0; a < r; a++) { for (int b = 0; b < r; b++) S[a][b] = tr ? A[R[b]][C[a]] : A[R[a]][C[b]]; S[a][r] = -1; S[a][N] = 0; }
  for (int b = 0; b < r; b++) S[r][b] = 1; S[r][r] = 0; S[r][N] = 1;
  for (int c = 0; c < N; c++) {
    int q = c; for (int i = c + 1; i < N; i++) if (fabs(S[i][c]) > fabs(S[q][c])) q = i;
    if (fabs(S[q][c]) < 1e-14) return 0;
    if (q != c) for (int j = c; j <= N; j++) { double t = S[q][j]; S[q][j] = S[c][j]; S[c][j] = t; }
    for (int i = c + 1; i < N; i++) { double f = S[i][c] / S[c][c]; if (f != 0) for (int j = c; j <= N; j++) S[i][j] -= f * S[c][j]; }
  }
  for (int i = N - 1; i >= 0; i--) { double t = S[i][N]; for (int j = i + 1; j < N; j++) t -= S[i][j] * p[j]; p[i] = t / S[i][i]; }
  double sum = 0; for (int i = 0; i < r; i++) { if (p[i] < -1e-9) return 0; if (p[i] < 0) p[i] = 0; sum += p[i]; }
  for (int i = 0; i < r; i++) p[i] /= sum;
  return 1;
}
/* Simplex first; whenever its two bounds differ by more than 1e-14, enumerate all square supports and keep the
 * best certified lower and upper bound separately (each bound is valid for any strategy, so this cannot be wrong). */
static void mgame(double A[5][5], int k, int l, double *x, double *y, double *lb, double *ub) {
  mgame0(A, k, l, x, y, lb, ub);
  if (*ub - *lb <= 1e-14) return;
  for (int R = 1; R < 1 << k; R++) for (int C = 1; C < 1 << l; C++) {
    if (__builtin_popcount(R) != __builtin_popcount(C)) continue;
    int r = 0, c = 0, ri[5], ci[5]; double p[6];
    for (int i = 0; i < k; i++) if (R >> i & 1) ri[r++] = i;
    for (int j = 0; j < l; j++) if (C >> j & 1) ci[c++] = j;
    if (equal(A, ri, ci, r, 1, p)) { double b = 9;
      for (int j = 0; j < l; j++) { double t = 0; for (int i = 0; i < r; i++) t += p[i] * A[ri[i]][j]; if (t < b) b = t; }
      if (b > *lb) { *lb = b; for (int i = 0; i < k; i++) x[i] = 0; for (int i = 0; i < r; i++) x[ri[i]] = p[i]; } }
    if (equal(A, ri, ci, r, 0, p)) { double b = -9;
      for (int i = 0; i < k; i++) { double t = 0; for (int j = 0; j < r; j++) t += A[i][ci[j]] * p[j]; if (t > b) b = t; }
      if (b < *ub) { *ub = b; for (int j = 0; j < l; j++) y[j] = 0; for (int j = 0; j < r; j++) y[ci[j]] = p[j]; } }
    if (*ub - *lb <= 1e-14) return;
  }
}
/* side=+1: update hi with ub; side=-1: update lo with lb; one Gauss-Seidel sweep in one of 4 scan orders.
 * Returns the largest change. */
double sweep(int M, int c1, int d1, int c2, int d2, double *V, int side, int ord) {
  G g = {M, c1, d1, c2, d2}; int w = M + 1; double mx = 0;
  for (int a = 0; a <= M; a++) for (int b = 0; b <= M; b++) {
    int n = ord & 1 ? M - a : a, m = ord & 2 ? M - b : b, I[5], J[5], k, l;
    double A[5][5], x[5], y[5], lb, ub;
    build(&g, V, n, m, A, I, J, &k, &l); mgame(A, k, l, x, y, &lb, &ub);
    double v = side > 0 ? ub : lb, *p = &V[n * w + m];
    /* v <= *p for hi (v >= *p for lo) holds by monotonicity; clamp rounding noise */
    if (side > 0 ? v < *p : v > *p) { double dv = fabs(v - *p); if (dv > mx) mx = dv; *p = v; }
  }
  return mx;
}
/* Iterate both sides until max(hi-lo)<tol or maxit sweeps; returns sweeps used. */
int bracket(int M, int c1, int d1, int c2, int d2, double *hi, double *lo, double tol, int maxit, double *width) {
  int S = (M + 1) * (M + 1), it;
  for (it = 0; it < maxit; it++) {
    sweep(M, c1, d1, c2, d2, hi, 1, it & 3); sweep(M, c1, d1, c2, d2, lo, -1, it & 3);
    if (it % 8 == 7) { double wd = 0; for (int s = 0; s < S; s++) if (hi[s] - lo[s] > wd) wd = hi[s] - lo[s]; *width = wd; if (wd < tol) return it + 1; }
  }
  return it;
}
/* One Jacobi application at V: TV (midpoint), stage duality gap, |TV-V|, and strategies (indexed by action). */
void stage(int M, int c1, int d1, int c2, int d2, const double *V, double *gap, double *res, double *X, double *Y) {
  G g = {M, c1, d1, c2, d2}; int w = M + 1;
  for (int n = 0; n <= M; n++) for (int m = 0; m <= M; m++) {
    int I[5], J[5], k, l, s = n * w + m; double A[5][5], x[5], y[5], lb, ub;
    build(&g, V, n, m, A, I, J, &k, &l); mgame(A, k, l, x, y, &lb, &ub);
    gap[s] = ub - lb; res[s] = fabs(0.5 * (ub + lb) - V[s]);
    for (int i = 0; i < 5; i++) X[5 * s + i] = Y[5 * s + i] = 0;
    for (int i = 0; i < k; i++) X[5 * s + I[i]] = x[i];
    for (int j = 0; j < l; j++) Y[5 * s + J[j]] = y[j];
  }
}
/* Certified one-step bounds: lb[s] <= (TV)[s] <= ub[s] up to rounding. */
void tbounds(int M, int c1, int d1, int c2, int d2, const double *V, double *lbv, double *ubv) {
  G g = {M, c1, d1, c2, d2}; int w = M + 1;
  for (int n = 0; n <= M; n++) for (int m = 0; m <= M; m++) {
    int I[5], J[5], k, l; double A[5][5], x[5], y[5], lb, ub;
    build(&g, V, n, m, A, I, J, &k, &l); mgame(A, k, l, x, y, &lb, &ub);
    lbv[n * w + m] = lb; ubv[n * w + m] = ub;
  }
}
/* Sure-safety sets.  S1[s]=1 iff player 1 has a pure action at every state of S1 that never loses and never leaves
 * S1 (greatest such set); S2 likewise for player 2.  Then v>=0 on S1 and v<=0 on S2. */
void safe(int M, int c1, int d1, int c2, int d2, int *S1, int *S2) {
  G g = {M, c1, d1, c2, d2}; int w = M + 1, ch = 1;
  for (int s = 0; s < w * w; s++) S1[s] = S2[s] = 1;
  while (ch) { ch = 0;
    for (int n = 0; n <= M; n++) for (int m = 0; m <= M; m++) {
      int I[5], J[5], k = acts(n, m, c1, d1, c2, I), l = acts(m, n, c2, d2, c1, J), s = n * w + m;
      for (int side = 0; side < 2; side++) {
        int *S = side ? S2 : S1; if (!S[s]) continue;
        int any = 0;
        for (int i = 0; i < (side ? l : k) && !any; i++) { int ok = 1;
          for (int j = 0; j < (side ? k : l) && ok; j++) {
            int a = side ? I[j] : I[i], b = side ? J[i] : J[j], o = outcome(a, b);
            if (o) { if (o == (side ? 1 : -1)) ok = 0; continue; }
            int n2 = n - cost(a, c1, d1), m2 = m - cost(b, c2, d2); if (n2 > M) n2 = M; if (m2 > M) m2 = M;
            if (!S[n2 * w + m2]) ok = 0;
          }
          any = ok; }
        if (!any) { S[s] = 0; ch = 1; }
      }
    } }
  (void)g;
}
