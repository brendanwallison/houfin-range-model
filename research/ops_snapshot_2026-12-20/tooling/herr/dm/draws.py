"""Posterior draws -> parameter sets for finalfig.

SMC (laplace_fit_smc_pws8/9) writes smc_final.npz 'x' = (n_particles, 432): the fit's 435 optimizer coordinates with the
three SMC_FIX_TAIL coordinates removed (cbc_counts[3], natal.gamma_raw, natal.g_adult = full indices 427, 429, 430, values
0.460, -8.218, 0.122). All three are observation-side nuisance coordinates AFTER the 412 model coordinates, so the model
part of a draw is x[:412] whether the row has 432 or 435 entries (_maybe_reduce refuses to fix a model coordinate).
The 412 model coordinates map to sample sites through the SAME MapCoordinates laplace_fit_diag.py builds (trace of
build_model_2d with observer_route_eps zeroed; excluded: observer_route_eps, and dispersal_logit_* under Veit departure).
Sites that are not coordinates (observer_route_eps, dispersal_logit_*, laplace_* blocks) keep their MAP values; none of
them enters the population dynamics.

expand_full(x) returns the 435 vector (for completeness / other tools); to_params(x) the {site: value} dict core.Model.run
takes. verify(): constrain(x0_init of the SMC reference file) must reproduce the MAP params, and the coordinate names must
equal the SMC file's names."""
import os, sys
import numpy as np
import jax.numpy as jnp
from numpyro import handlers
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from core import ap
from local_map_coordinates import MapCoordinates

FIX_IDX = (427, 429, 430)
FIX_VAL = (0.460, -8.218, 0.122)       # SMC log smc_fix_tail (fit values); observation-side, never read by the dynamics
N_FULL = 435


class DrawMap:
    def __init__(self, M, map_params):
        self.M = M; self.map = dict(map_params)
        lat = dict(M.base); lat.update({k: jnp.asarray(v) for k, v in self.map.items()})
        lat['observer_route_eps'] = jnp.zeros(int(np.asarray(lat['observer_route_eps']).size))
        tr = handlers.trace(handlers.seed(handlers.substitute(ap.build_model_2d, data=lat), 101)).get_trace(data=M.data, prior_scale=1.)
        excluded = [s for s in (['dispersal_logit_intercept', 'dispersal_logit_slope'] if ap.VEIT_DEPARTURE else []) if s in tr and tr[s]['type'] == 'sample' and not tr[s].get('is_observed')]   # 12-19: DROP_DEAD removes these sites
        self.coords = MapCoordinates(tr, exclude=excluded + ['observer_route_eps']); del tr
        self.nc = int(np.asarray(self.coords.x0).size)

    @staticmethod
    def expand_full(x):
        x = np.asarray(x, np.float64)
        if x.size == N_FULL:
            return x
        if x.size != N_FULL - len(FIX_IDX):
            raise ValueError(f'draw has {x.size} coordinates; expected 432 (SMC) or 435 (fit)')
        keep = np.array([i for i in range(N_FULL) if i not in FIX_IDX]); full = np.zeros(N_FULL)
        full[keep] = x; full[list(FIX_IDX)] = FIX_VAL
        return full

    def to_params(self, x):
        # vipnk (12-05): the fixed SMC tail coordinates always follow the model coordinates, so the model part is x[:nc]
        # whatever the row length (candidate: 438 sampled / 441 full; old models 432 / 435)
        x = np.asarray(x, np.float64)
        if x.size < self.nc:
            raise ValueError(f'draw has {x.size} coordinates < {self.nc} model coordinates')
        vals = self.coords.constrain(jnp.asarray(x[:self.nc]))
        P = dict(self.map); P.update({k: np.asarray(vals[k]) for k in self.coords.names})
        return P

    def verify(self, smc_ref_npz):
        z = np.load(smc_ref_npz)
        names = [str(s) for s in z['names']]
        if names != list(self.coords.names):
            raise ValueError(f'coordinate names differ from the SMC file: {names} vs {list(self.coords.names)}')
        P = self.to_params(z['x0_init'])
        err = max(float(np.max(np.abs(np.asarray(P[k], np.float64) - np.asarray(self.map[k], np.float64)))) for k in self.coords.names)
        x0err = float(np.max(np.abs(np.asarray(self.coords.x0) - np.asarray(z['x0_init'], np.float64)[:self.nc])))
        return dict(n_model_coords=self.nc, names_match=True, max_abs_site_err_vs_MAP=err, x0_vs_smc_x0_init_maxabs=x0err)


def load_draws(path, n=0, seed=0):
    """npz with 'x' (n_draws, 432|435) [+ optional 'w' weights]; returns list of (label, x). n>0: evenly spaced subset."""
    z = np.load(path); X = np.asarray(z['x'])
    if X.ndim == 3:
        X = X.reshape(-1, X.shape[-1])
    idx = np.arange(len(X)) if not n or n >= len(X) else np.unique(np.linspace(0, len(X) - 1, n).round().astype(int))
    stem = os.path.splitext(os.path.basename(path))[0]
    return [(f'{stem}_d{i:04d}', X[i]) for i in idx]
