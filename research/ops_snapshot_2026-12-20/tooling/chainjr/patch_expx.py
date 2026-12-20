"""12-17 patch_expx (user): softplus -> exp swaps, default off.
HOUFIN_F_EXP=1   : fecundity link F_max = exp(.) ; alpha_f prior mapped to the same median (loc' = log softplus(loc),
                   scale' = scale * sigmoid(loc) / softplus(loc), delta method).
HOUFIN_EXP_POS=1 : positivity transforms -> exp with priors mapped the same way: field amplitudes w_scale,
                   native-lineage disease effect (-exp), Allee n50.
(capacity link: existing overlay switch capacity_level_prior.link = exp.)"""
import sys, re
from pathlib import Path
root = Path(sys.argv[1]) / 'src' / 'model'
f = root / 'age_fields.py'; s = f.read_text(encoding='utf-8')
old = "        F_max_val = jnn.softplus(alpha_f + gamma_f * H_r_local + d_r)\n"
assert s.count(old) == 1
s = s.replace(old, "        F_max_val = (jnp.exp if __import__('os').environ.get('HOUFIN_F_EXP', '0') == '1' else jnn.softplus)(alpha_f + gamma_f * H_r_local + d_r)   # patch_expx\n")
f.write_bytes(s.encode('utf-8'))
f = root / 'age_priors.py'; s = f.read_text(encoding='utf-8')
helper = '''
F_EXP = _os_sk.environ.get('HOUFIN_F_EXP', '0') == '1'      # patch_expx
EXP_POS = _os_sk.environ.get('HOUFIN_EXP_POS', '0') == '1'  # patch_expx
def _sp_np(x): return float(np.log1p(np.exp(x)))
def _lnmap(loc, sc):   # Normal(loc, sc) under softplus -> Normal on log scale with the same median, delta-method scale
    loc = jnp.asarray(loc, dtype=float); sp = jnn.softplus(loc)
    return jnp.log(sp), jnp.asarray(sc) * jnn.sigmoid(loc) / sp
'''
anchor = "REC_PRIOR = _os_sk.environ.get('HOUFIN_REC_PRIOR', '0') == '1'"
assert s.count(anchor) == 1; s = s.replace(anchor, anchor + helper, 1)
# fecundity prior
old = '''    priors['alpha_f'] = numpyro.sample("alpha_f", dist.Normal(
        float(_fp.get("loc", 2.0)), float(_fp.get("scale", 0.5)) * prior_scale))  # Fecundity'''
assert s.count(old) == 1
s = s.replace(old, '''    _fl, _fs = float(_fp.get("loc", 2.0)), float(_fp.get("scale", 0.5))
    if F_EXP: _fl, _fs = (float(v) for v in _lnmap(_fl, _fs))   # patch_expx
    priors['alpha_f'] = numpyro.sample("alpha_f", dist.Normal(_fl, _fs * prior_scale))  # Fecundity''')
# amplitudes
old = '''        jnn.softplus(numpyro.sample("w_scale_raw", dist.Normal(_ah_loc, _ah_sc))),'''
assert s.count(old) == 1
s = s.replace(old, '''        (jnp.exp(numpyro.sample("w_scale_raw", dist.Normal(*_lnmap(_ah_loc, _ah_sc)))) if EXP_POS else   # patch_expx
         jnn.softplus(numpyro.sample("w_scale_raw", dist.Normal(_ah_loc, _ah_sc)))),''')
# native disease effect
old = '''        -jnn.softplus(numpyro.sample(
            "disease_b_native_raw",
            dist.Normal(float(_p["native_resistance_raw_loc"]),
                        float(_p["native_resistance_raw_scale"]) * prior_scale)))))'''
assert s.count(old) == 1
s = s.replace(old, '''        (-jnp.exp(numpyro.sample("disease_b_native_raw", dist.Normal(   # patch_expx
            *_lnmap(float(_p["native_resistance_raw_loc"]), float(_p["native_resistance_raw_scale"]) * prior_scale))))
         if EXP_POS else
        -jnn.softplus(numpyro.sample(
            "disease_b_native_raw",
            dist.Normal(float(_p["native_resistance_raw_loc"]),
                        float(_p["native_resistance_raw_scale"]) * prior_scale))))))''')
# Allee n50
old = '''    n50_raw = numpyro.sample(
        "n50_raw", dist.Normal(float(_ALLEE_PRIOR["n50_raw_loc"]),
                               float(_ALLEE_PRIOR["n50_raw_scale"]) * prior_scale))
    n50 = jnn.softplus(n50_raw)'''
assert s.count(old) == 1
s = s.replace(old, '''    if EXP_POS:   # patch_expx
        n50_raw = numpyro.sample("n50_raw", dist.Normal(*_lnmap(float(_ALLEE_PRIOR["n50_raw_loc"]),
                                                                float(_ALLEE_PRIOR["n50_raw_scale"]) * prior_scale)))
        n50 = jnp.exp(n50_raw)
    else:
        n50_raw = numpyro.sample(
            "n50_raw", dist.Normal(float(_ALLEE_PRIOR["n50_raw_loc"]),
                                   float(_ALLEE_PRIOR["n50_raw_scale"]) * prior_scale))
        n50 = jnn.softplus(n50_raw)''')
f.write_bytes(s.encode('utf-8')); print('patched')
