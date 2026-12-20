"""patch_noblate.py (12-09, user decision via the editor, register B16): remove the epizootic late-arrival term
beta_late * tau_arr(x) (disease_b_late * onset_decades). Switch HOUFIN_NO_BLATE=1 (default off = current model exactly): no
'disease_b_late' sample site and no prior term; the term enters the disease fields as 0. usage: python patch_noblate.py <code_root>"""
import sys
from pathlib import Path
p = Path(sys.argv[1]) / 'src/model/age_priors.py'; s = p.read_text()
if 'NO_BLATE' in s:
    print('already patched'); sys.exit(0)
a = "_SMOOTH_KINKS = _os_sk.environ.get('HOUFIN_SMOOTH_KINKS') == '1'"
assert s.count(a) == 1
s = s.replace(a, "NO_BLATE = _os_sk.environ.get('HOUFIN_NO_BLATE', '0') == '1'   # patch_noblate (12-09, B16): drop the epizootic late-arrival term\n" + a)
b = """    priors['disease_b_late'] = numpyro.sample(
        "disease_b_late",
        dist.Normal(float(_p["late_arrival_loc"]),
                    float(_p["late_arrival_scale"]) * prior_scale),
    )
"""
assert s.count(b) == 1, s.count(b)
s = s.replace(b, """    priors['disease_b_late'] = (0.0 if NO_BLATE else numpyro.sample(   # patch_noblate: no site, no prior when removed
        "disease_b_late",
        dist.Normal(float(_p["late_arrival_loc"]),
                    float(_p["late_arrival_scale"]) * prior_scale),
    ))
""")
p.write_text(s); print('patched', p)
