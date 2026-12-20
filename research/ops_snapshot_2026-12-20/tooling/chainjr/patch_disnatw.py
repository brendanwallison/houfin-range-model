"""patch_disnatw (12-17, user): HOUFIN_DIS_NATW=1 -> disease_b_native's covariate = the native dispersal weight
(native_departure_weight_grid: 1 on the pre-1970 native range, linear taper to 0 over native_weight.taper_km), replacing
the raw core 1 / margin .5 seed map. The 1902 seed keeps the seed map. Default off = unchanged."""
import sys
f = sys.argv[1].rstrip('/\\') + '/src/model/age_priors.py'
s = open(f, newline='', encoding='utf-8').read()
if 'patch_disnatw' in s: print('already patched'); sys.exit()
a = '        "native_shape": native_shape,\n'
assert s.count(a) == 1
s = s.replace(a, '        "native_shape": (jnp.asarray(native_departure_weight_grid(np.asarray(data[\'initpop_latent\']))[land_rows, land_cols])\n'
                 '                         if _os_sk.environ.get(\'HOUFIN_DIS_NATW\', \'0\') == \'1\' else native_shape),   # patch_disnatw\n')
open(f, 'w', newline='', encoding='utf-8').write(s); print('patched', f)
