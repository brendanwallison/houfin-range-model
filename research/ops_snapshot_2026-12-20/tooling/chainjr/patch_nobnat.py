"""patch_nobnat (12-17, user): HOUFIN_NO_BNATIVE=1 -> no native-lineage disease term: disease_b_native = 0, no
disease_b_native_raw site (as HOUFIN_NO_WSEV does for the regional field). Default off = unchanged."""
import sys
f = sys.argv[1].rstrip('/\\') + '/src/model/age_priors.py'
s = open(f, newline='', encoding='utf-8').read()
if 'patch_nobnat' in s: print('already patched'); sys.exit()
a = ('    priors[\'disease_b_native\'] = numpyro.deterministic(\n        "disease_b_native",\n        -jnn.softplus(numpyro.sample(\n')
assert s.count(a) == 1
s = s.replace(a, '    priors[\'disease_b_native\'] = (jnp.zeros(()) if _os_sk.environ.get(\'HOUFIN_NO_BNATIVE\', \'0\') == \'1\' else numpyro.deterministic(   # patch_nobnat\n        "disease_b_native",\n        -jnn.softplus(numpyro.sample(\n')
b = ('                        float(_p["native_resistance_raw_scale"]) * prior_scale))),\n    )\n')
assert s.count(b) == 1
s = s.replace(b, '                        float(_p["native_resistance_raw_scale"]) * prior_scale)))))\n')
open(f, 'w', newline='', encoding='utf-8').write(s); print('patched', f)
