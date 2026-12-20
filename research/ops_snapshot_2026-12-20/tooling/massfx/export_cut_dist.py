"""export_cut_dist.py (12-08, editor request item 1): DISTANCE-LIMITED source export cut for CAND2 (best fit; provisional).
As export_cut.py (nonlinear replay from 2010, isolation_replay machinery, read in 2025), but only source departures that would
LAND farther than D from their origin are removed: source birds move with copies of every kernel (introduced and native,
juvenile radial pieces and adult; adult journey pieces rebuilt from them) whose real-space mass beyond D (cell-centre distance,
54-km grid) is set to zero, while the edge corrections stay those of the full kernels, so the cut mass is simply lost.
Departure probabilities, settlement, journey survival and everything else are unchanged; non-source cells move as fitted.
Sources = occupied (11-17 rule, 2010-25) cells with C > 1.05 (strong) or C >= 1 (all). D in 100, 200, 300, 500, 800 km.
Checks: D = infinity (no truncation) must equal the no-cut replay; D large -> smoothly to it.
Output: MASSFX_CAND2/export_cut_dist.json (+ per-variant 2025 breeders npz)."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from core import jnp, af
import jax
import contribution_budget_pnk as CB

OUT = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2'; C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache'
START = 2010; DS = [100, 200, 300, 500, 800]; CELL = 54.0
t00 = time.time(); log = lambda *s: print(f'[ecd {time.time() - t00:.0f}s]', *s, flush=True)
M = core.Model(); P = core.load_params(core.MAP_PARAMS); R = M.run(P, audit=False); x, states = R['x'], R['states']
ctx = CB.pp_context(af, x, states)
lr, lc, land, zero, qc = ctx['lr'], ctx['lc'], ctx['land'], ctx['zero'], ctx['qc']; has_res = ctx['res'] is not None
yb = x.get('yearling_breeding', False)
yrs = np.asarray(M.years).astype(int); start = int(np.searchsorted(yrs, START))
m = np.load(f'{C}/MAP.npz', allow_pickle=True); meta = np.load(f'{C}/meta.npz', allow_pickle=True)
assert np.array_equal(meta['rows'], np.asarray(lr)) and np.array_equal(meta['cols'], np.asarray(lc))
ty = (yrs >= 2010) & (yrs <= 2025)
occ = (m['mated'][ty].astype(np.float32) >= .5).mean(0) >= .5; Cc = np.nan_to_num(m['C_2010_2025'], nan=-1.); lp = m['lampot_2010_2025']
l1 = meta['l1']; REG = {'GP': l1 == 9, 'ETF': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13]), 'ALL': np.ones_like(occ)}
SRC = {'strong': occ & (Cc > 1.05), 'all': occ & (Cc >= 1)}


def trunc(Kfft, D):
    """zero the real-space kernel beyond D km (index 0 = origin, wraparound), back to FFT; works on (..., Ly, Lx)."""
    Kfft = jnp.asarray(Kfft); Ly, Lx = Kfft.shape[-2:]
    iy = np.minimum(np.arange(Ly), Ly - np.arange(Ly)); ix = np.minimum(np.arange(Lx), Lx - np.arange(Lx))
    d = CELL * np.sqrt(iy[:, None] ** 2 + ix[None, :] ** 2)
    keep = jnp.asarray(d <= D + 1e-6)
    kr = jnp.fft.ifft2(Kfft)
    return jnp.fft.fft2(jnp.where(keep, kr, 0.))


def x_trunc(D):
    xt = dict(x)
    if D is None:
        return xt
    xt['juvenile_fft_kernel_stack'] = trunc(x['juvenile_fft_kernel_stack'], D); xt['adult_fft_kernel'] = trunc(x['adult_fft_kernel'], D)
    nk = x.get('native_kernels')
    if nk is not None:
        nk = list(nk); nk[1] = trunc(nk[1], D); nk[3] = trunc(nk[3], D); xt['native_kernels'] = tuple(nk)
    return xt


def replay(srcmask, D):
    S = zero.at[lr, lc].set(jnp.asarray(srcmask, jnp.float64)); keep = 1. - S
    xt = x_trunc(D); ctx_t = CB.pp_context(af, xt, states)

    def step(carry, t):
        a, j, Rr = carry
        sa, sj, f, k, c, move, _, cs, _ = CB.pp_setup(af, x, ctx, t, a, j, Rr if has_res else None)
        _, _, _, _, _, move_t, _, _, _ = CB.pp_setup(af, xt, ctx_t, t, a, j, Rr if has_res else None)
        apn, jsn, jan = move(a * keep, j * keep)
        aps, jss, jas = move_t(a * S, j * S)
        ap, js, ja = apn + aps, jsn + jss, jan + jas
        sa, sj, dm = CB._pp_disease(x, ctx, t, sa, sj, ap, js, ja)
        new = af.reproduction_age_structured(ap, js, ja * dm, sa, sj, f, k, c, x['allee_gamma'], allee_relative=x.get('allee_relative', False),
                                             yearling_breeding=yb, veit=x.get('veit_reproduction', False), c_s=cs)
        fr = CB._res_update(x, Rr, ap, new[0], js, sj, ja * dm) if has_res else None
        mult = 1. if x.get('process_noise') is None else jnp.exp(zero.at[lr, lc].set(x['process_noise'][t]))
        new = tuple(jnp.maximum(v * land, 0.) * mult for v in new)
        if qc is not None:
            fq = CB.quasi_extinction_factor(new[0] + new[1], qc); new = tuple(v * fq for v in new)
        Rn = (fr * new[0]) if has_res else Rr
        return (new[0], new[1], Rn), new[0][lr, lc]
    na, nj = jnp.asarray(states[1]), jnp.asarray(states[2])
    R0 = (jnp.asarray(states[3])[start - 1] * na[start - 1]) if has_res else zero
    _, out = jax.jit(lambda: jax.lax.scan(step, (na[start - 1], nj[start - 1], R0), jnp.arange(start, x['time'])))()
    return np.asarray(jax.block_until_ready(out))


fitted = np.asarray(states[1])[start:, np.asarray(lr), np.asarray(lc)]
ref = replay(SRC['strong'], None)                                       # D = infinity: no truncation -> must equal the fitted run
res = dict(check_untruncated_vs_fitted_maxabs_rel=float(np.abs(ref - fitted).max() / fitted.max()), D_km=DS, variants={})
log('check', res['check_untruncated_vs_fitted_maxabs_rel'])
N25 = fitted[-1].astype(np.float64)
for sv, sm in SRC.items():
    for D in DS:
        o = replay(sm, D); c25 = o[-1].astype(np.float64)
        r = dict(src_cells=int(sm.sum()), sources_retained=float(c25[sm].sum() / N25[sm].sum()),
                 occupied_retained=float(c25[occ].sum() / N25[occ].sum()))
        for g, gm in REG.items():
            hs = occ & (lp < 1) & gm & ~sm
            r[f'habitat_sink_retained_{g}'] = float(c25[hs].sum() / N25[hs].sum()) if hs.any() else None
            ss = occ & (Cc < .95) & gm & ~sm
            r[f'strong_sink_retained_{g}'] = float(c25[ss].sum() / N25[ss].sum()) if ss.any() else None
        res['variants'][f'{sv}_D{D}'] = r
        np.savez_compressed(f'{OUT}/export_cut_dist_{sv}_D{D}.npz', Na2025=c25.astype(np.float32), src=sm)
        log(sv, D, json.dumps(r))
json.dump(res, open(f'{OUT}/export_cut_dist.json', 'w'), indent=1); log('ECDDONE')
