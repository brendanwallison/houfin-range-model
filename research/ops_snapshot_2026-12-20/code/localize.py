"""localize.py OUT ref=params.npz fit=params.npz [...] (11-19): where does the population data resist? Per fit, from a model trace
(as heldout_blocks_rows.py): BBS training rows' conditional NB NLL at the fit's own route effects, and range-absence rows' cost
(laplace_fit_diag acost: w k log1p(s Na / k), k = presence_k .43724), summed by era x CEC Level I ecoregion; printed as the
change vs the first label (positive = worse). CBC is not split (its circle-effect Laplace solve is not replicated here)."""
import os, sys
from pathlib import Path
import numpy as np, rasterio
from scipy.special import gammaln
sys.path.insert(0, str(Path(os.environ['TAKEOVER_CODE_ROOT']) / 'research' / 'exp'))
import jax.numpy as jnp
from numpyro import handlers
from harness import Sandbox, ap
outdir = Path(sys.argv[1]); outdir.mkdir(parents=True, exist_ok=True)
sb = Sandbox(os.environ['SBX_REFINED'])
ok = np.asarray(sb.obs_ok); y = np.asarray(sb.data['observed_results'])[ok].astype(float)
held = (np.asarray(sb.data['obs_weight']) <= 0)[ok]
yr = np.asarray(sb.years)[np.asarray(sb.data['obs_time_indices'])][ok].astype(int)
r, c = np.asarray(sb.data['obs_rows'])[ok], np.asarray(sb.data['obs_cols'])[ok]
with rasterio.open('/work/07980/bwa386/ls6/houfin/processed/grid54/regions/cec_level1_54km.tif') as s_:
    E1 = s_.read(1)
eco = E1[r, c]
REG = {9: 'Great Plains', 8: 'E Temperate Forests', 10: 'N American Deserts', 6: 'NW Forested Mtns', 13: 'S Semiarid Highlands',
       12: 'Temperate Sierras', 11: 'Mediterranean Calif', 7: 'Marine W Coast'}
bera = np.where(yr < 1994, 0, np.where(yr < 2021, 1, 2)); BERA = ['1966-93', '1994-2020', '2021-25']
za = np.load('/work/07980/bwa386/ls6/houfin/research/takeover_claude/inits/range_absence_final.npz')
at, ar, ac, aw = za['t'], za['row'], za['col'], za['w']; ayr = np.asarray(sb.years)[at]
aera = np.where(ayr < 1951, 0, np.where(ayr < 1994, 1, 2)); AERA = ['1902-50', '1951-93', '1994-2025']; aeco = E1[ar, ac]
K = .43724203275856455; scale = float(sb.data['pop_scalar']); sig_cfg = None


def nb(yv, m, ph):
    m = np.maximum(m, 1e-12)
    return gammaln(yv + ph) - gammaln(ph) - gammaln(yv + 1) + ph * np.log(ph / (ph + m)) + yv * np.log(m / (ph + m))


res = {}
for arg in sys.argv[2:]:
    lab, path = arg.split('=', 1)
    lat = {k: jnp.asarray(v) for k, v in sb.lat.items()}
    with np.load(path) as z:
        lat.update({k: jnp.asarray(z[k]) for k in z.files if not k.startswith('laplace_route_')})
    tr = handlers.trace(handlers.seed(handlers.condition(ap.build_model_2d, data=lat), rng_seed=104)).get_trace(data=sb.data, prior_scale=1.)
    mu = np.asarray(tr['expected_obs']['value'])[ok]; phi = np.asarray(tr['obs_concentration']['value'])[ok]
    bb = -nb(y, mu, phi); bb[held | ~np.isfinite(y)] = 0.0
    Na = np.asarray(tr['Na_grid']['value'])[at, ar, ac] * scale
    ab = aw * K * np.log1p(np.maximum(Na, 0.) / K)
    res[lab] = (bb, ab); np.savez(outdir / f"rows_{lab}.npz", bbs=bb, absn=ab, eco=eco, bera=bera, aeco=aeco, aera=aera)
    print(lab, 'BBS train cond NLL %.1f, absence cost %.1f' % (bb.sum(), ab.sum()), flush=True)
labs = list(res); r0 = labs[0]
for lab in labs[1:]:
    db = res[lab][0] - res[r0][0]; da = res[lab][1] - res[r0][1]
    print(f'\n### {lab} - {r0}: BBS (training rows, conditional) by era x ecoregion; total {db.sum():+.1f}')
    for code, nm in REG.items():
        m = eco == code
        print(f'  {nm:22s} ' + ' '.join(f'{BERA[e]} {db[m & (bera == e)].sum():+8.1f}' for e in range(3)) + f'  all {db[m].sum():+8.1f}')
    print(f'  other                  all {db[~np.isin(eco, list(REG))].sum():+8.1f}')
    print(f'### absences by era x ecoregion; total {da.sum():+.1f}')
    for code, nm in REG.items():
        m = aeco == code
        print(f'  {nm:22s} ' + ' '.join(f'{AERA[e]} {da[m & (aera == e)].sum():+8.1f}' for e in range(3)) + f'  all {da[m].sum():+8.1f}')
    np.savez(outdir / f'{lab}_vs_{r0}.npz', dbbs=db, dabs=da, eco=eco, yr=yr, aeco=aeco, ayr=ayr)
