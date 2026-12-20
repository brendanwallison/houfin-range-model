"""12-17: do route offsets absorb thin marginal populations? Per training observer-route: mean process prediction without
the offset (mu0), mean observed count, fitted offset (log scale), region (CEC L1 mode). Compare fits (route SD 1.0 vs 0.5).
Usage: offset_margin.py OUT.npz label=params.npz ..."""
import os, sys
from pathlib import Path
import numpy as np, rasterio
sys.path.insert(0, str(Path(os.environ['TAKEOVER_CODE_ROOT']) / 'research' / 'exp'))
import jax.numpy as jnp
from numpyro import handlers
from harness import Sandbox, ap
from src.config_utils import load_age_model_config
sb = Sandbox(os.environ['SBX_REFINED'])
sig_cfg = float(load_age_model_config()['population_model']['observation']['observer_effect']['sigma_u'])
ok = np.asarray(sb.obs_ok)
y = np.asarray(sb.data['observed_results'])[ok].astype(float)
trn = (np.asarray(sb.data['obs_weight']) > 0)[ok]
idx = np.asarray(sb.data['obs_obsroute_idx'])[ok]
r, c = np.asarray(sb.data['obs_rows'])[ok], np.asarray(sb.data['obs_cols'])[ok]
yr = np.asarray(sb.years)[np.asarray(sb.data['obs_time_indices'])][ok].astype(int)
with rasterio.open('/work/07980/bwa386/ls6/houfin/processed/grid54/regions/cec_level1_54km.tif') as _s:
    eco = _s.read(1)[r, c]
m = trn & (idx >= 0) & np.isfinite(y)
out = {}
for arg in sys.argv[2:]:
    lab, path = arg.split('=', 1)
    lat = {k: jnp.asarray(v) for k, v in sb.lat.items()}
    with np.load(path) as z:
        lat.update({k: jnp.asarray(z[k]) for k in z.files if not k.startswith('laplace_route_')})
        sig = float(z['laplace_route_sigma']); rm = float(z['laplace_route_mean'])
    tr = handlers.trace(handlers.seed(handlers.condition(ap.build_model_2d, data=lat), rng_seed=104)).get_trace(data=sb.data, prior_scale=1.)
    mu = np.asarray(tr['expected_obs']['value'])[ok]
    eps = np.asarray(lat['observer_route_eps']); eff = sig_cfg * eps[np.maximum(idx, 0)]
    mu0 = mu * np.exp(-eff + rm)
    u, inv = np.unique(idx[m], return_inverse=True)
    n = np.bincount(inv)
    out[lab + '_mu0'] = np.bincount(inv, mu0[m]) / n
    out[lab + '_mu'] = np.bincount(inv, mu[m]) / n
    out[lab + '_off'] = sig_cfg * eps[u] - rm
    out[lab + '_sig'] = sig
    print(lab, 'sigma', sig, 'routes', u.size, flush=True)
out['y'] = np.bincount(inv, y[m]) / n; out['n'] = n; out['idx'] = u
out['eco'] = np.array([np.bincount(eco[m][inv == k]).argmax() for k in range(u.size)])
out['yr0'] = np.array([yr[m][inv == k].min() for k in range(u.size)])
np.savez(sys.argv[1], **out)
