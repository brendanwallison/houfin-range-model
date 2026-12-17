# patch_cen1127: field_corr.centred (default false = unchanged). True: sample the field coefficients directly,
#   field_corr_coef[m, j] ~ Normal(w_j * s_m, w_j * tau_j)   (centred form of b_j = w_j (s + d_j), d_j ~ Normal(0, tau_j))
# The model (joint distribution of w, s, b) is identical; only the sampled coordinates change (d -> b). Density relation:
#   log p_centred(w, s, b) = log p_noncentred(w, s, d) - M * sum_j log w_j,   d = b / w - s.
import sys
p = sys.argv[1] + "/src/model/age_priors.py"
s = open(p).read()
old = """    dev_sd = float(_FIELD_CORR.get("deviation_sd", 1.0))
    with numpyro.plate("env_features", M_features, dim=-2):
        shared = numpyro.sample("manifold_factor", dist.Normal(0.0, 1.0))                     # (M, 1)
        with numpyro.plate("field_corr_fields", 4 if _FC_ALL else 2, dim=-1):
            _dsf = _FIELD_CORR.get("deviation_sd_fields")   # code_pws1122
            _dscale = (jnp.asarray([float(v) for v in _dsf]) if (_dsf is not None and _FC_ALL) else dev_sd)
            dev = numpyro.sample("field_corr_deviation", dist.Normal(0.0, _dscale * prior_scale))  # (M, 2): Sa, K
"""
new = """    dev_sd = float(_FIELD_CORR.get("deviation_sd", 1.0))
    _CEN = bool(_FIELD_CORR.get("centred", False))   # patch_cen1127
    if _CEN and not (_FC_ALL and not _FIELD_CORR.get("k_on_demography", False) and not _FIELD_CORR.get("sa_on_h", False)):
        raise ValueError("field_corr.centred needs free_fields=all without k_on_demography / sa_on_h")
    with numpyro.plate("env_features", M_features, dim=-2):
        shared = numpyro.sample("manifold_factor", dist.Normal(0.0, 1.0))                     # (M, 1)
        with numpyro.plate("field_corr_fields", 4 if _FC_ALL else 2, dim=-1):
            _dsf = _FIELD_CORR.get("deviation_sd_fields")   # code_pws1122
            _dscale = (jnp.asarray([float(v) for v in _dsf]) if (_dsf is not None and _FC_ALL) else dev_sd)
            if _CEN:   # patch_cen1127: centred coordinates b = w (s + d) sampled directly
                coef = numpyro.sample("field_corr_coef", dist.Normal(w_scale[None, :] * shared, w_scale[None, :] * _dscale * prior_scale))
                dev = numpyro.deterministic("field_corr_deviation", coef / w_scale[None, :] - shared)
            else:
                dev = numpyro.sample("field_corr_deviation", dist.Normal(0.0, _dscale * prior_scale))  # (M, 2): Sa, K
"""
assert s.count(old) == 1, "anchor"
s = s.replace(old, new)
old2 = """    w_env = numpyro.deterministic("w_env", field_corr_coefficients(shared, dev, w_scale))
    unit = w_env / w_scale[None, :]"""
new2 = """    w_env = numpyro.deterministic("w_env", coef if _CEN else field_corr_coefficients(shared, dev, w_scale))   # patch_cen1127
    unit = w_env / w_scale[None, :]"""
assert s.count(old2) == 1, "anchor2"
s = s.replace(old2, new2)
open(p, "w").write(s); print("patched", p)
