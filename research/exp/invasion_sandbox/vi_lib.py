"""vi_lib.py (12-03): model-free helpers for the VI vs SMC-HMC comparison (DESK_REFIT_PLAN_2026-12.md, 'VI vs SMC-HMC posterior
comparison'). Pure numpy; imported by vi_fit.py on TACC and by vi_compare.py locally.

- psis(logw): Pareto-smoothed importance sampling (Vehtari, Simpson, Gelman, Yao, Gabry 2024): generalized Pareto fit to the
  largest M = min(n/5, 3 sqrt n) raw weights by the Zhang & Stephens (2009) profile method with the weakly informative prior of
  Vehtari et al. (k shrunk toward 0.5 with 10 pseudo-observations), tail replaced by expected order statistics, truncation at
  max raw weight. Returns (smoothed normalised log weights, k_hat).
- sliced_w2(A, B, n_proj, rng): sliced 2-Wasserstein distance (random unit directions; quantile matching on a common grid).
- mmd2(A, B, bw): unbiased squared MMD, Gaussian kernel; bw = median heuristic of the pooled sample when None.
- gauss_logpdf_chol(u, m, C): log N(u; m, C C^T).
"""
import numpy as np


def _gpdfit(x):
    """Zhang & Stephens (2009) GPD fit with Vehtari et al. prior; x = exceedances (> 0), sorted ascending. Returns (k, sigma)."""
    n = len(x)
    PRIOR = 3
    m = 30 + int(np.sqrt(n))
    bs = 1.0 - np.sqrt(m / (np.arange(1, m + 1, dtype=float) - 0.5))
    bs /= PRIOR * x[int(n / 4 + 0.5) - 1]
    bs += 1.0 / x[-1]
    ks = np.log1p(-bs[:, None] * x).mean(axis=1)
    L = n * (np.log(-(bs / ks)) - ks - 1.0)
    w = 1.0 / np.exp(L - L[:, None]).sum(axis=1)
    keep = w >= 10 * np.finfo(float).eps
    w = w[keep] / w[keep].sum(); bs = bs[keep]
    b = (bs * w).sum()
    k = np.log1p(-b * x).mean()
    sigma = -k / b
    k = (n * k + 10 * 0.5) / (n + 10)          # weakly informative prior toward 0.5
    return k, sigma


def _gpinv(p, k, sigma):
    if abs(k) < 1e-12:
        return -sigma * np.log1p(-p)
    return sigma * np.expm1(-k * np.log1p(-p)) / k


def psis(logw):
    """Returns (normalised smoothed log weights, k_hat). Non-finite log weights get -inf."""
    lw = np.asarray(logw, np.float64).copy()
    lw[~np.isfinite(lw)] = -np.inf
    n = lw.size
    M = int(min(np.ceil(n / 5.0), np.ceil(3 * np.sqrt(n))))
    lw = lw - lw.max()
    order = np.argsort(lw)
    k_hat = np.inf
    if M >= 5 and np.isfinite(lw[order[-M - 1]]):
        cut = lw[order[-M - 1]]
        tail_idx = order[-M:]
        ex = np.exp(lw[tail_idx]) - np.exp(cut)
        if np.all(ex > 0) and len(np.unique(ex)) > 1:
            k_hat, sigma = _gpdfit(np.sort(ex))
            if np.isfinite(k_hat):
                p = (np.arange(1, M + 1) - 0.5) / M
                sm = np.log(_gpinv(p, k_hat, sigma) + np.exp(cut))
                sm = np.minimum(sm, 0.0)                          # truncate at the largest raw weight (lw max = 0)
                lw[tail_idx] = sm                                  # tail_idx ascending in raw weight
    m = lw.max(); lw = lw - (m + np.log(np.exp(lw - m).sum()))
    return lw, float(k_hat)


def ess_from_logw(lw):
    w = np.exp(lw - lw.max()); w /= w.sum(); return float(1.0 / (w ** 2).sum())


def sliced_w2(A, B, n_proj=500, rng=None, n_q=200):
    rng = np.random.default_rng(0) if rng is None else rng
    d = A.shape[1]
    P = rng.standard_normal((d, n_proj)); P /= np.linalg.norm(P, axis=0, keepdims=True)
    qs = (np.arange(n_q) + 0.5) / n_q
    a = np.quantile(A @ P, qs, axis=0); b = np.quantile(B @ P, qs, axis=0)
    return float(np.sqrt(((a - b) ** 2).mean()))


def median_bw(Z, max_n=600, rng=None):
    rng = np.random.default_rng(1) if rng is None else rng
    if len(Z) > max_n:
        Z = Z[rng.choice(len(Z), max_n, replace=False)]
    D = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    return float(np.sqrt(np.median(D[np.triu_indices(len(Z), 1)])))


def mmd2(A, B, bw):
    def k(X, Y):
        D = (X ** 2).sum(1)[:, None] + (Y ** 2).sum(1)[None, :] - 2 * X @ Y.T
        return np.exp(-np.maximum(D, 0) / (2 * bw ** 2))
    na, nb = len(A), len(B)
    Kaa = k(A, A); Kbb = k(B, B); Kab = k(A, B)
    return float((Kaa.sum() - np.trace(Kaa)) / (na * (na - 1)) + (Kbb.sum() - np.trace(Kbb)) / (nb * (nb - 1)) - 2 * Kab.mean())


def gauss_logpdf_chol(u, m, C):
    from scipy.linalg import solve_triangular
    z = solve_triangular(C, (np.atleast_2d(u) - m).T, lower=True)
    n = C.shape[0]
    return -0.5 * (z ** 2).sum(0) - np.log(np.abs(np.diag(C))).sum() - 0.5 * n * np.log(2 * np.pi)
