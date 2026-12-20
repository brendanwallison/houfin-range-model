# patch_natprior 12-18 (user): native-lineage disease term restated as the PRIOR CENTRE of the regional severity field.
#   w_eff = w_dev + b_native * c, w_dev ~ N(0, sev_scale) (the existing site disease_w_sev), b_native = -softplus(raw) (existing site),
#   c = least-squares coefficients of the native map on the 24 severity basis functions (with a level, a, which is NOT added:
#   the field is land-centred, so only the in-span, level-free part enters). Equivalent to w_eff ~ N(b_native c, sev_scale^2 I).
#   The separate b_native * native_shape term is removed from severity. Switch HOUFIN_NATIVE_PRIOR=1 (default off = FIN exactly).
import sys
root = sys.argv[1]; p = root + '/src/model/age_priors.py'
s = open(p, encoding='utf-8', newline='').read()
old = '        "w_sev": priors[\'disease_w_sev\'],\n'
assert s.count(old) == 1
new = ('        "w_sev": (priors[\'disease_w_sev\'] + priors[\'disease_b_native\'] * _NP_C if _NATPRIOR else priors[\'disease_w_sev\']),   # patch_natprior\n')
s = s.replace(old, new)
old2 = '        "b_native": priors[\'disease_b_native\'],\n'
assert s.count(old2) == 1
s = s.replace(old2, '        "b_native": (jnp.zeros(()) if _NATPRIOR else priors[\'disease_b_native\']),   # patch_natprior: no separate term\n')
old3 = '    disease = {\n        "sev_basis": data[\'disease_sev_basis\'],\n'
assert s.count(old3) == 1
pre = ('    _NATPRIOR = _os_sk.environ.get(\'HOUFIN_NATIVE_PRIOR\', \'0\') == \'1\'   # patch_natprior 12-18\n'
       '    if _NATPRIOR:\n'
       '        _nm = np.asarray(jnp.asarray(native_departure_weight_grid(np.asarray(data[\'initpop_latent\']))[land_rows, land_cols])\n'
       '                         if _os_sk.environ.get(\'HOUFIN_DIS_NATW\', \'0\') == \'1\' else np.asarray(data['initpop_latent'])[np.asarray(land_rows), np.asarray(land_cols)], np.float64)\n'
       '        _Bn = np.asarray(data[\'disease_sev_basis\'], np.float64)                    # (n_basis, N_land)\n'
       '        _cf = np.linalg.lstsq(np.column_stack([np.ones(_nm.size), _Bn.T]), _nm, rcond=None)[0]\n'
       '        _NP_C = jnp.asarray(_cf[1:]); numpyro.deterministic(\'native_prior_level_a\', jnp.asarray(_cf[0]))\n'
       '        numpyro.deterministic(\'native_prior_c\', _NP_C)\n'
       '    else:\n'
       '        _NP_C = None\n')
s = s.replace(old3, pre + old3)
open(p, 'w', encoding='utf-8', newline='').write(s); print('patched', p)
