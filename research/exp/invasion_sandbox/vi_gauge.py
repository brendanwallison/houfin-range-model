"""vi_gauge.py (12-04): gauge-shifted starting mean for VI (vi_fit.py, env VI_INIT_GAUGE=1; default off).

Why. In the field_corr habitat block the data see only the coefficients b_j = w_j (s + d_j) (level) and w_j s (within readout),
w_j = softplus(w_scale_raw_j). The joint mode (the SMC reference x0 = vi_fit's xc) ignores the volume factor that the posterior
mass carries along the amplitude-factor trade-off, so it sits at amplitudes too large (W3_R1: w 4.19/9.63/8.43/5.45 at the mode vs
2.52/8.32/6.20/3.99 in the SMC bulk; ledger row 454). Every VI family started at u = 0 stays partway up that ridge, where the factor
coordinates are narrower by the amplitude ratio.

The move. ONE common scale lam: w_j -> w_j / lam, s -> lam s, d_j -> lam d_j (whitened deviation coordinates scale the same way).
This is the only move that leaves EVERY data-facing quantity exactly unchanged: level b_j, within w_j s, and the field-scale
correlations (scale-free). Per-field scales are not a gauge here, because s is shared across the four fields and the within readout
reads w_j s, so changing one w_j alone changes the fit.

The rule for lam (no SMC information). Laplace marginal along the gauge, at the mode, with the mode's own Hessian H:
    log m(lam) = log N(x_w(lam); 0, I) + sum_j log |dx_wj / dlog w_j|            (amplitude prior, whitened raw coordinates)
                 - lam^2 |z0|^2 / 2                                             (N(0, I) prior on z = (s, x_d) at the moved point)
                 - 1/2 sum_i log(1 + h_i / lam^2)                               (= n_z log lam - 1/2 log det(H_d + lam^2 I))
with h_i the eigenvalues of the data part of the z-block curvature, H_d = H_zz - I (the whitened z prior has Hessian I exactly).
The last term is the volume factor: each data-pinned direction (h_i >> lam^2) adds log lam, each prior-dominated one adds ~0.
Without it (the profile) the argmax is lam = 1 (= the mode) by construction. W3_R1: lam = 1.305 -> w 3.21/7.38/6.46/4.17
(the SMC bulk, used only as a check, implies per-field 1.66/1.16/1.36/1.37, geometric mean 1.37).
"""
import numpy as np


def _field_indices(labels):
    ix = {l: i for i, l in enumerate(labels)}
    M = sum(1 for l in labels if l.startswith('manifold_factor['))
    iS = [ix[f'manifold_factor[{m}]'] for m in range(M)]
    nD = sum(1 for l in labels if l.startswith('field_corr_deviation['))
    iD = [ix[f'field_corr_deviation[{i}]'] for i in range(nD)]
    iW = [ix[f'w_scale_raw[{j}]'] for j in range(4)]
    return np.array(iS), np.array(iD), np.array(iW)


def check_supported(ap, labels):
    """Refuse model forms where the common scale is not an exact gauge."""
    mp = dict(ap._MANIFOLD_PRIOR); fc = dict(mp.get('field_corr') or {}); ah = dict(ap._POP_SPEC.get('amplitude_hier') or {})
    rd = dict(getattr(ap, '_READOUT', {}) or {})
    bad = []
    if str(mp.get('form')) != 'field_corr': bad.append('manifold_prior.form != field_corr')
    if fc.get('centred'): bad.append('field_corr.centred')
    if ah.get('enabled'): bad.append('amplitude_hier')
    if rd.get('within_amp_free') or rd.get('within_amp_fixed') is not None: bad.append('readout within amplitudes not tied to w_scale')
    if rd.get('within_field_corr'): bad.append('readout.within_field_corr (its own deviations; add them to the scaled block first)')
    if any(l.startswith(('manifold_idio', 'fec_free_dev', 'field_corr_coef', 'w_scale_within_raw')) for l in labels):
        bad.append('extra field sites present')
    if bad:
        raise SystemExit('REFUSE VI_INIT_GAUGE: ' + '; '.join(bad))


def gauge_lambda(x0, H, labels, amp_loc, amp_scale, bounds=(-1.5, 1.5)):
    """SMC-free common scale (module docstring). Returns lam, the profile argmax (should be ~1 at a mode) and the data eigenvalues."""
    from scipy.optimize import minimize_scalar
    iS, iD, iW = _field_indices(labels)
    iz = np.concatenate([iS, iD])
    h = np.linalg.eigvalsh(H[np.ix_(iz, iz)] - np.eye(iz.size))
    z0 = np.asarray(x0)[iz]; loc, sc = np.asarray(amp_loc, float), np.asarray(amp_scale, float)
    w0 = np.logaddexp(0., loc + sc * np.asarray(x0)[iW])

    def amp(ll):
        w = w0 / np.exp(ll); xw = (np.log(np.expm1(w)) - loc) / sc
        return -.5 * np.sum(xw ** 2) + np.sum(np.log(w / (sc * -np.expm1(-w))))

    def prof(ll):
        return amp(ll) - .5 * np.exp(2 * ll) * np.sum(z0 ** 2)

    def marg(ll):
        return prof(ll) - .5 * np.sum(np.log1p(np.maximum(h, 0.) / np.exp(2 * ll)))
    lm = minimize_scalar(lambda v: -marg(v), bounds=bounds, method='bounded').x
    lp = minimize_scalar(lambda v: -prof(v), bounds=bounds, method='bounded').x
    return float(np.exp(lm)), float(np.exp(lp)), h


def gauge_move(x, labels, lam, amp_loc, amp_scale):
    """x with w -> w / lam, s -> lam s, x_d -> lam x_d (exact gauge; every data-facing coefficient unchanged)."""
    iS, iD, iW = _field_indices(labels)
    loc, sc = np.asarray(amp_loc, float), np.asarray(amp_scale, float)
    y = np.array(x, np.float64)
    w = np.logaddexp(0., loc + sc * y[iW]) / lam
    y[iW] = (np.log(np.expm1(w)) - loc) / sc
    y[iS] = lam * y[iS]; y[iD] = lam * y[iD]
    return y


def gauge_shift(xc, Lw, labels, H, ap, lam=None):
    """Shifted start for vi_fit: returns dict(x, u, lam, lam_profile, w_before, w_after). u solves x = xc + Lw u.
    H = the Hessian at xc (smc_mass.npz 'H'); ap = the age_priors module (amplitude prior, form checks)."""
    check_supported(ap, labels)
    mp = dict(ap._MANIFOLD_PRIOR); loc, sc = mp['amplitude_loc'], mp['amplitude_scale']
    lam_p = None
    if lam is None:
        lam, lam_p, _ = gauge_lambda(xc, H, labels, loc, sc)
    x = gauge_move(xc, labels, lam, loc, sc)
    u = np.linalg.solve(Lw, x - np.asarray(xc, np.float64))
    _, _, iW = _field_indices(labels)
    wb = np.logaddexp(0., np.asarray(loc) + np.asarray(sc) * np.asarray(xc)[iW]); wa = np.logaddexp(0., np.asarray(loc) + np.asarray(sc) * x[iW])
    return dict(x=x, u=u, lam=float(lam), lam_profile=lam_p, w_before=wb, w_after=wa)
