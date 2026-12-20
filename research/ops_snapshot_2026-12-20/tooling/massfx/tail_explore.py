"""tail_explore.py: kernel structure + measured means for the tail-vs-mean tests (ledger 707)."""
import os, sys
import numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from core import jnp, af
import contribution_budget_pnk as CB
from src.model import age_priors as AP

CELL = 54.0
M = core.Model(); P = core.load_params(core.MAP_PARAMS); R = M.run(P, audit=False); x, states = R['x'], R['states']
ctx = CB.pp_context(af, x, states)
js = np.asarray(x['juvenile_fft_kernel_stack']); print('juv stack', js.shape, js.dtype, 'weights', None if x.get('juvenile_kernel_weights') is None else np.asarray(x['juvenile_kernel_weights']).shape)
print('juv edge', np.asarray(x['juvenile_edge_correction_stack']).shape, 'adult edge', np.asarray(x['adult_edge_correction']).shape, 'adult fft', np.asarray(x['adult_fft_kernel']).shape)
print('EXACT_MEMB', None if af.EXACT_MEMB is None else np.asarray(af.EXACT_MEMB).shape, 'PATH_FINE', getattr(AP, 'PATH_FINE', None), 'FINE_PARENT', getattr(AP, 'FINE_PARENT', None))
print('LKT keys', list(AP._LKT.keys()) if getattr(AP, '_LKT', None) is not None else None)
Ly, Lx = js.shape[-2:]
iy = np.minimum(np.arange(Ly), Ly - np.arange(Ly)); ix = np.minimum(np.arange(Lx), Lx - np.arange(Lx))
d = CELL * np.sqrt(iy[:, None] ** 2 + ix[None, :] ** 2)


def stats(Kfft, name):
    kr = np.real(np.fft.ifft2(np.asarray(Kfft)))
    if kr.ndim == 3:
        piece_mass = kr.sum((1, 2)); kr = kr.sum(0)
    else:
        piece_mass = None
    tot = kr.sum(); mean = (kr * d).sum() / tot; off = d > 0; mean_off = (kr * d)[off].sum() / kr[off].sum()
    q = [float(d.ravel()[np.argsort(d.ravel())][np.searchsorted(np.cumsum(kr.ravel()[np.argsort(d.ravel())]) / tot, p)]) for p in (.5, .9, .99)]
    print(f'{name}: mass {tot:.6f} mean {mean:.1f} km  mean excl own cell {mean_off:.1f}  own-cell share {kr[0, 0] / tot:.4f}  min {kr.min():.2e}  quantiles50/90/99 {q}  beyond 2x mean {kr[d > 2 * mean].sum() / tot:.4f} beyond 1x {kr[d > mean].sum() / tot:.4f}')
    if piece_mass is not None:
        print('   piece masses', np.round(piece_mass, 4))
    return mean


stats(x['juvenile_fft_kernel_stack'], 'introduced juvenile'); stats(x['adult_fft_kernel'], 'introduced adult')
if ctx['natk']:
    stats(ctx['juv_n'], 'native juvenile'); stats(ctx['ad_n'], 'native adult')
    print('iota land mean', float(np.asarray(ctx['iota']).mean()))
for k in ('natk_mean_km_juv', 'natk_mean_km_ad', 'lk_mean_km_juv', 'lk_mean_km_ad', 'lk_dbar_juv', 'lk_dbar_ad'):
    if k in R['trc']:
        print(k, np.asarray(R['trc'][k]['value']))
print([k for k in R['trc'] if 'mean' in k and ('lk' in k or 'natk' in k)])
# edge reconstruction check
land_pad = np.zeros((Ly, Lx)); lm = np.asarray(x['land_mask']) > .5; land_pad[:lm.shape[0], :lm.shape[1]] = lm
lf = np.fft.fft2(land_pad)


def edges(kr):
    kn = kr / kr.sum(axis=(-2, -1), keepdims=True)
    e = np.real(np.fft.ifft2(lf * np.conj(np.fft.fft2(kn))))[..., :lm.shape[0], :lm.shape[1]]
    return np.where(lm, np.maximum(e, 1e-12), 1.)
jr = np.real(np.fft.ifft2(js)); je = np.asarray(x['juvenile_edge_correction_stack'])
print('juv edge recompute max abs diff (land)', np.abs(edges(jr) - je)[:, lm].max())
print('adult edge recompute max abs diff', np.abs(edges(np.real(np.fft.ifft2(np.asarray(x['adult_fft_kernel'])))) - np.asarray(x['adult_edge_correction']))[lm].max())
