# patch_leff1127 (user 11-27: "Yes, you should fix this"): LIVE recaptures by banders are reported in proportion to banding EFFORT at the
# destination cell-year, saturating: rho_live(e) = f + (1 - f) E / (E + h), E = House Finch banding events in cell e in the encounter year.
# Replaces, for live records only, the distance decay and the station term delta. Public reports unchanged (distance decay + HYDE).
# Config: population_model.encounter_type.live_effort {enabled, file, half_median, half_sd_log, floor_logit_mu, floor_logit_sd}; absent = unchanged.
import sys
R = sys.argv[1]
p = R + "/src/model/age_priors.py"; s = open(p).read()
if "patch_leff1127" not in s:
    a = 'ENCOUNTER_TYPE = bool(_ENC.get("enabled", False))   # code_mv: movement records split live recapture / public report\n'
    assert s.count(a) == 1; s = s.replace(a, a + '_LEFF = dict(_ENC.get("live_effort") or {})   # patch_leff1127\n')
    b = '        if str(_ENC.get("prior", "halfnormal")) == "lognormal":   # patch_dlogn1127\n'
    assert s.count(b) == 1
    s = s.replace(b, '        if _LEFF.get("enabled"):   # patch_leff1127: effort-driven live reporting replaces delta\n'
                     '            numpyro.sample("live_effort_log_half", dist.Normal(float(np.log(float(_LEFF.get("half_median", 12.0)))), float(_LEFF.get("half_sd_log", 1.0))))\n'
                     '            numpyro.sample("live_effort_logit_floor", dist.Normal(float(_LEFF.get("floor_logit_mu", -2.944)), float(_LEFF.get("floor_logit_sd", 1.0))))\n'
                     '        el' + b.lstrip())
    open(p, "w").write(s); print("patched", p)
p = R + "/research/exp/invasion_sandbox/natal_lik.py"; s = open(p).read()
if "patch_leff1127" not in s:
    a = "        if _bn is not None:   # code_mv: reporting at the destination scales with human density at the recovery year\n"
    assert s.count(a) == 1
    s = s.replace(a, "        if 'live_effort_log_half' in trace and 'effort' in cache:   # patch_leff1127: live reporting ~ bander effort at destination\n"
                     "            if S['live'] is None:\n"
                     "                raise ValueError('live_effort needs a records file with the encounter-type column (col 5)')\n"
                     "            _E = cache['effort'][jnp.clip(S['t'] + S['gap'], 0, cache['effort'].shape[0] - 1)]\n"
                     "            _h = jnp.exp(g('live_effort_log_half')); _f = jax.nn.sigmoid(g('live_effort_logit_floor'))\n"
                     "            rho = jnp.where(S['live'][:, None], _f + (1.0 - _f) * _E / (_E + _h), rho)\n" + a)
    open(p, "w").write(s); print("patched", p)
p = R + "/research/exp/invasion_sandbox/laplace_fit_diag.py"; s = open(p).read()
if "patch_leff1127" not in s:
    a = "        # code_mv 2026-11-15 hydepub: population_model.report_hyde.natal_public_only (default false = the term as before): the\n"
    assert s.count(a) == 1
    s = s.replace(a, "        _LEc = dict(dict(ap._POP_SPEC.get('encounter_type') or {}).get('live_effort') or {})   # patch_leff1127\n"
                     "        if _LEc.get('enabled'):\n"
                     "            _ez = np.load(_LEc['file']); _e = np.asarray(_ez['e'], np.float64)\n"
                     "            if _e.shape[0] != len(sb.years) or int(_ez['years'][0]) != int(np.asarray(sb.years)[0]):\n"
                     "                raise ValueError(f'live_effort file years {_ez[\"years\"][0]}..{_ez[\"years\"][-1]} != model years')\n"
                     "            nat['cache']['effort'] = jnp.asarray(_e)\n"
                     "            print(json.dumps(dict(stage='natal_live_effort', file=_LEc['file'], cell_years_nonzero=int((_e > 0).sum()))), flush=True)\n" + a)
    open(p, "w").write(s); print("patched", p)
