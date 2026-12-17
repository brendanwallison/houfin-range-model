"""Build reference-kernel npz files (regref, 2026-11-19) for population_model.reference_kernels (code_ref).

Each kernel = mixture of V&L area densities exp(-(r/b)^a)/r (radial density k(r) = a/(b Gamma(1/a)) exp(-(r/b)^a)), integrated
over origin AND destination cells (= origin uniform in its 54-km cell, isotropic direction):
  near field (r <= RN = 600 km): exact radial quadrature against a precomputed ring matrix (share of a move of length r from a
    uniform point that lands in each cell offset; 1,500 log-spaced radii from 1e-6 km, 20 x 20 origins x 360 bearings);
  far field (r > RN): the cell-integrated tent quadrature of regk_build.vl_master (S = 31) on the truncated density.
Why not the learned-kernel table / vl_master alone: for small shapes the scale b falls far below the 1.7-km sub-sample spacing
and the r >= .87 km floor, so the own-cell mass is not resolved (checked and reported by `check`).
Normalised to unit mass over the domain (as the model's masters). Pieces = the 12 wedge x band memberships of
lk_table_cont_wide.npz x master; juv_real = 12 western then 12 eastern pieces; ad_real likewise; mW = the regk origin ramp
(1 west of 100 W, 0 east of 95 W) from the regkBBL input.

Usage: python regref_build.py SPEC.json OUT.npz      SPEC: {"juvW": [[w, a, b], ...], "juvE": ..., "adW": ..., "adE": ...}
       python regref_build.py check                  validation vs vl_master / table
"""
import os, sys, json, pickle, time
import numpy as np
from scipy.special import gammaln, gammaincc
TAB = '/mnt/e/Datasets/houfin/grid54/sandbox/LEARNK/lk_table_cont_wide.npz'
REGK = '/mnt/e/Datasets/houfin/grid54/inputs_shape/J200_established1951_vlFA_nativeMX_regkBBL/metadata.pkl'
CACHE = '/mnt/e/Datasets/houfin/grid54/sandbox/REGREF/cache/ring_matrix.npz'
CELL, RN, H = 54.0, 600.0, 14
Ly, Lx = 133, 223


def ring_matrix():
    if os.path.exists(CACHE):
        z = np.load(CACHE); return z['r'], z['w'], z['M']
    r = np.logspace(-6, np.log10(RN), 1500)
    w = np.zeros_like(r); d = np.diff(r); w[:-1] += d / 2; w[1:] += d / 2
    n = 20; u = (np.arange(n) + .5) / n; U, V = np.meshgrid(u, u); U, V = U.ravel(), V.ravel()
    th = np.arange(360) * 2 * np.pi / 360; c, s = np.cos(th), np.sin(th)
    W = 2 * H + 1; M = np.zeros((r.size, W * W))
    for i, ri in enumerate(r):
        ox = np.floor(U[:, None] + ri / CELL * c[None]).astype(int).ravel(); oy = np.floor(V[:, None] + ri / CELL * s[None]).astype(int).ravel()
        M[i] = np.bincount((oy + H) * W + (ox + H), minlength=W * W) / ox.size
    np.savez(CACHE, r=r, w=w, M=M)
    return r, w, M


def logk(r, a, b):
    return np.log(a) - np.log(b) - gammaln(1 / a) - (np.maximum(r, 1e-300) / b) ** a


def master(comps, S=31):
    r, w, M = ring_matrix()
    f = sum(c[0] * np.exp(logk(r, c[1], c[2])) for c in comps)
    near = (f * w) @ M
    p0 = sum(c[0] * float(1 - gammaincc(1 / c[1], (r[0] / c[2]) ** c[1])) for c in comps)
    K = np.zeros((Ly, Lx)); W = 2 * H + 1
    oy, ox = np.divmod(np.arange(W * W), W); oy -= H; ox -= H
    np.add.at(K, (oy % Ly, ox % Lx), near)
    K[0, 0] += p0
    # far field: tent quadrature of the truncated area density g(r) = k(r) / (2 pi r), r > RN
    x = np.concatenate([np.arange(Lx // 2 + 1), -np.arange(Lx // 2, 0, -1)]).astype(np.float64)
    y = np.concatenate([np.arange(Ly // 2 + 1), -np.arange(Ly // 2, 0, -1)]).astype(np.float64)
    ks = np.arange(-(S - 1), S); sub = ks / S; wts = (S - np.abs(ks)) / float(S * S)
    far = np.zeros((Ly, Lx))
    for oy_, wy in zip(sub, wts):
        dy2 = (y + oy_)[:, None] ** 2
        for ox_, wx in zip(sub, wts):
            rr = np.sqrt(dy2 + ((x + ox_)[None, :]) ** 2) * CELL
            g = sum(c[0] * np.exp(logk(rr, c[1], c[2])) for c in comps) / (2 * np.pi * np.maximum(rr, 1e-9))
            far += wy * wx * np.where(rr > RN, g, 0.0)
    far *= CELL * CELL
    K = K + far
    return K / K.sum(), dict(near=float(near.sum() + p0), far=float(far.sum()), own=float((K / K.sum())[0, 0]))


def mW_grid():
    m = pickle.load(open(REGK, 'rb'))
    return np.asarray(m['regk_mW'], np.float64)


def build(spec, out):
    z = np.load(TAB); memb = z['memb'].astype(np.float64)
    assert np.allclose(memb.sum(0), 1, atol=1e-5), 'memberships do not sum to 1'
    ms, info = {}, {}
    for k in ('juvW', 'juvE', 'adW', 'adE'):
        ms[k], info[k] = master(spec[k])
        print(k, spec[k], info[k], flush=True)
    juv = np.concatenate([memb * ms['juvW'][None], memb * ms['juvE'][None]])
    ad = np.concatenate([memb * ms['adW'][None], memb * ms['adE'][None]])
    np.savez(out, juv_real=juv, ad_real=ad, mW=mW_grid(), n_west=np.int64(12), spec=json.dumps(spec), info=json.dumps(info),
             masters=np.stack([ms[k] for k in ('juvW', 'juvE', 'adW', 'adE')]))
    print('wrote', out, juv.shape, ad.shape, flush=True)


def check():
    sys.path.insert(0, '/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/nucal')
    z = np.load(TAB)
    ag, lb = z['a_grid'], z['logb_grid']
    for a, b in ((.468, 24.937), (.859, 76.893)):
        ia = int(np.argmin(abs(ag - a))); ib = int(np.argmin(abs(lb - np.log(b))))
        a0, b0 = ag[ia], np.exp(lb[ib])
        K, inf = master([(1.0, a0, b0)])
        T = z['table'][ia, ib].astype(np.float64); T = T / T.sum()
        print(f'check a {a0:.3f} b {b0:.3f}: exact own {K[0, 0]:.5f} vs table {T[0, 0]:.5f}; L1 {np.abs(K - T).sum():.2e}; '
              f'mean cell distance exact {(K * z["r_km"]).sum():.1f} vs table {(T * z["r_km"]).sum():.1f}; {inf}', flush=True)
    for a, mu in ((.224, 84.2), (.25, 30.), (.3, 50.), (.4, 100.)):   # small shapes: the table at its nearest node vs exact
        b = mu * np.exp(gammaln(1 / a) - gammaln(2 / a))
        ia = int(np.argmin(abs(ag - a))); ib = int(np.argmin(abs(lb - np.log(b))))
        K, inf = master([(1.0, ag[ia], np.exp(lb[ib]))])
        T = z['table'][ia, ib].astype(np.float64); T = T / T.sum()
        print(f'small shape a {ag[ia]:.3f} b {np.exp(lb[ib]):.4g} (mean ~{mu}): exact own-cell {K[0, 0]:.4f} vs table {T[0, 0]:.4f}; '
              f'L1 {np.abs(K - T).sum():.3f}; mean cell distance exact {(K * z["r_km"]).sum():.1f} vs table {(T * z["r_km"]).sum():.1f}', flush=True)


if __name__ == '__main__':
    t0 = time.time()
    if sys.argv[1] == 'check':
        check()
    else:
        build(json.load(open(sys.argv[1])), sys.argv[2])
    print(f'{time.time() - t0:.0f}s')
