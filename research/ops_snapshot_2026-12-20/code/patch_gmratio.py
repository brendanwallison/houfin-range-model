"""code_nleave (2026-11-20, user-approved, weakly informative): prior on the ratio of juvenile to adult GEOMETRIC-MEAN distance of
birds that LEAVE their 54-km cell, computed on the model's own grid from the unit-mass learned master kernels (cell-centre
distances on the wrapped FFT offsets, own cell excluded). Smooth in every kernel parameter (an expectation of log d).
population_model.leaver_gm_ratio {"enabled": true, "mean": log(2), "sd": 0.7}:
  log(gm_juv / gm_ad) ~ Normal(mean, sd). Deterministics lk_gm_leaver_km_juv / _ad.
Natal dispersal > breeding dispersal (Greenwood 1980; Paradis et al. 1998) as a statement about movers' distances."""
R = '/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/code_nleave/'
p = R + 'src/model/age_priors.py'
s = open(p, encoding='utf8').read()
old = '    numpyro.deterministic("lk_logb_juv", jnp.log(float(base[\'juv\'][1])) + s[\'juv\'])\n'
assert s.count(old) == 1, s.count(old)
new = old + '''    _GMR = dict(_POP_SPEC.get("leaver_gm_ratio") or {})
    if _GMR.get("enabled"):   # code_nleave 11-20: juvenile / adult geometric-mean LEAVER distance (own cell excluded), weak prior
        _Ly, _Lx = ms['juv'].shape[-2:]
        _iy = jnp.arange(_Ly); _ix = jnp.arange(_Lx)
        _dy = jnp.minimum(_iy, _Ly - _iy)[:, None]; _dx = jnp.minimum(_ix, _Lx - _ix)[None, :]
        _dkm = float(_GMR.get("cell_km", 54.0)) * jnp.sqrt((_dy ** 2 + _dx ** 2).astype(jnp.float64))
        _off = _dkm > 0
        _logd = jnp.where(_off, jnp.log(jnp.where(_off, _dkm, 1.0)), 0.0)
        _gm = {}
        for _k in ('juv', 'ad'):
            _m = jnp.where(_off, ms[_k], 0.0)
            _gm[_k] = numpyro.deterministic(f"lk_gm_leaver_km_{_k}", jnp.exp(jnp.sum(_m * _logd) / jnp.maximum(jnp.sum(_m), 1e-300)))
        _lr = jnp.log(_gm['juv'] / _gm['ad'])
        numpyro.factor("leaver_gm_ratio_prior", -0.5 * ((_lr - float(_GMR.get("mean", 0.6931471805599453))) / float(_GMR.get("sd", 0.7))) ** 2)
'''
s = s.replace(old, new)
open(p, 'w', encoding='utf8').write(s)
print('patched')
