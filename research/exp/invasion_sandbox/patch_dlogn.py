# patch_dlogn1127: encounter_type.prior = "lognormal" -> natal_live_home_delta ~ LogNormal(log(median), sd_log) (bounded away from 0:
# a station effect that exists but is weak). Default (absent) = HalfNormal(delta_sd), unchanged.
import sys
p = sys.argv[1] + "/src/model/age_priors.py"; s = open(p).read()
old = '        numpyro.sample("natal_live_home_delta", dist.HalfNormal(float(_ENC.get("delta_sd", 2.0))))\n'
new = ('        if str(_ENC.get("prior", "halfnormal")) == "lognormal":   # patch_dlogn1127\n'
       '            numpyro.sample("natal_live_home_delta", dist.LogNormal(float(np.log(float(_ENC["median"]))), float(_ENC["sd_log"])))\n'
       '        else:\n' + old.replace('        numpyro', '            numpyro'))
if "patch_dlogn1127" not in s:
    assert s.count(old) == 1; s = s.replace(old, new); open(p, "w").write(s); print("patched", p)
else: print("already", p)
