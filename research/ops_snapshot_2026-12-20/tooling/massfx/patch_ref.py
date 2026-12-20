"""A1 / B1 frozen reference (editor 12-08): no stop-gradient on live forward quantities. The breeder weights, the capacity field K
(settlement windows) and the adult survival used by the A1 ratio r and by B1's resident share come from a FIXED reference file
(env HOUFIN_LEAVE_REF = npz with years, W (n, Ny, Nx) year-end breeders, K (n, Ny, Nx), Sa (n, Ny, Nx), 2010-2025, and 'source'), built
once from a reference fit (CAND2_F now; the corrected-base MAP before production). Then r is an exact function of the movement parameters
and B1's Rbar(psi) = 1 - (1 - psi)(1 - Sa_bar) / (1 - Sa_bar (1 - psi)) (stationary share; Sa_bar = breeder-weighted reference adult
survival over the rate's cells) is an exact smooth function of psi. Apply after patch_b1.py.
usage: python patch_ref.py <code_root>"""
import sys
from pathlib import Path
R = Path(sys.argv[1])


def rep(s, old, new, n=1):
    k = s.count(old); assert k == n, (old[:90], k); return s.replace(old, new)


p = R / 'src/model/age_priors.py'; s = p.read_text()
if 'HOUFIN_LEAVE_REF' not in s:
    s = rep(s, """        _yrs = np.asarray(data['years']); _sel = np.flatnonzero((_yrs >= 2010) & (_yrs <= 2025))
        _Kt = jax.lax.stop_gradient(jnp.zeros((len(_sel),) + _land.shape).at[:, land_rows, land_cols].set(K_flat[_sel]))
        _Wt = jax.lax.stop_gradient(Na_grid[_sel])
""", """        _refp = _os_sk.environ.get('HOUFIN_LEAVE_REF')   # frozen reference (patch_ref.py): weights, K, Sa from a reference fit
        if not _refp:
            raise ValueError('HOUFIN_LEAVE_REAL / HOUFIN_PSI_ANNUAL need HOUFIN_LEAVE_REF (frozen reference npz)')
        _ref = np.load(_refp)
        if not (np.all(np.asarray(_ref['years']) >= 2010) and np.all(np.asarray(_ref['years']) <= 2025)):
            raise ValueError('reference years must be 2010-2025')
        _Kt = jnp.asarray(_ref['K'], jnp.float64); _Wt = jnp.asarray(_ref['W'], jnp.float64); _Sat = jnp.asarray(_ref['Sa'], jnp.float64)
        _sel = np.arange(_Kt.shape[0])
""")
    s = rep(s, """                _ws = _Wt * _sets[_rg][None]
                _Rbar = numpyro.deterministic(f'resident_share_{_rg}', jnp.sum(_ws * _sim[3][_sel]) / jnp.maximum(jnp.sum(_ws), 1e-300))""",
            """                _ws = _Wt * _sets[_rg][None]
                _Sab = jnp.sum(_ws * _Sat) / jnp.maximum(jnp.sum(_ws), 1e-300)          # reference breeder-weighted adult survival
                _Rbar = numpyro.deterministic(f'resident_share_{_rg}', 1.0 - (1.0 - _res_in) * (1.0 - _Sab) / (1.0 - _Sab * (1.0 - _res_in)))""")
    p.write_text(s)
print('reference patched', R)
