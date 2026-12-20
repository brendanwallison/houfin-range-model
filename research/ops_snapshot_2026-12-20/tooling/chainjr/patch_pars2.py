"""patch_pars2 (12-16): five parsimony switches, each a NEW env switch, default OFF (all off = code_cand7jr5_fl behaviour).
  HOUFIN_NO_DEPCAP=1   dep_cap() -> identity (the DEP_CAP=1 code path, incl. _res_dep_scale's 4-tuple, is kept; needs
                       HOUFIN_DEP_CAP=1 and HOUFIN_DEP_LOGIT=1)
  HOUFIN_NO_AGEPRIOR=1 local_age_structure_regularizer factor (Beta(1.01,1.01) x effective_sites) not added
  HOUFIN_RH_ONE=1      one HYDE reporting slope site rh_q_report (rh_q_bbl's prior) feeds both report_hyde_beta_bbl and _natal;
                       rh_q_bbl / rh_q_natal not sampled; init = report_hyde.bbl.init (laplace_fit_diag's missing-key rule)
  HOUFIN_NO_WSEV=1     disease_w_sev not sampled; the severity field term is exactly 0
  HOUFIN_DROP_DEAD=1   unread coordinates leave the fit: dispersal_logit_intercept / _slope (Veit departure), nest_mean_delta
                       columns with no count rows (substrate_unknown, card; data-checked at start), and the tail slots
                       natal.gamma_raw (--natal_gamma_fixed), natal.g_adult (encounter_type), cbc_counts[3] (drift fixed)
usage: python patch_pars2.py TREE      (idempotent: an already-patched tree is verified and left unchanged)"""
import sys, re

root = sys.argv[1].rstrip('/\\')
MARK = 'patch_pars2'


def edit(rel, reps):
    f = f'{root}/{rel}'
    s = open(f, newline='', encoding='utf-8').read()
    if MARK in s:
        for old, new in reps:
            assert new in s, f'{rel}: partially patched? missing replacement starting {new[:80]!r}'
        print(f'{rel}: already patched ({len(reps)} edits verified)')
        return
    for old, new in reps:
        assert s.count(old) == 1, f'{rel}: anchor count {s.count(old)} for {old[:100]!r}'
        s = s.replace(old, new)
    open(f, 'w', newline='', encoding='utf-8').write(s)
    print(f'{rel}: patched ({len(reps)} edits)')


# ---------------------------------------------------------------------------------------------------- age_forward.py
AF = [(
    '''def dep_cap(z):
    """patch_depcap: identity for z <= .95, .95 + .05 tanh((z - .95)/.05) above (C1, < 1)."""
    return jnp.where(z <= 0.95, z, 0.95 + 0.05 * jnp.tanh((z - 0.95) / 0.05))
''',
    '''NO_DEPCAP = _os_dc.environ.get('HOUFIN_NO_DEPCAP', '0') == '1'   # patch_pars2: smooth .95 cap removed (C2)
def dep_cap(z):
    """patch_depcap: identity for z <= .95, .95 + .05 tanh((z - .95)/.05) above (C1, < 1).
    patch_pars2 HOUFIN_NO_DEPCAP: identity everywhere; every DEP_CAP call site (here, natal_lik, laplace_fit_diag) goes
    through this function, so the DEP_CAP=1 structure (incl. _res_dep_scale's separate mobile share) is unchanged."""
    if NO_DEPCAP:
        return z
    return jnp.where(z <= 0.95, z, 0.95 + 0.05 * jnp.tanh((z - 0.95) / 0.05))
'''), (
    '''DEP_NATIVE_ALT = DEP_LOGIT or NATIVE_NEUTRAL
''',
    '''DEP_NATIVE_ALT = DEP_LOGIT or NATIVE_NEUTRAL
if NO_DEPCAP and not (DEP_CAP and DEP_LOGIT):   # patch_pars2
    raise ValueError('HOUFIN_NO_DEPCAP needs HOUFIN_DEP_CAP=1 (its code path is kept) and HOUFIN_DEP_LOGIT=1 (sigmoid departure)')
''')]

# ---------------------------------------------------------------------------------------------------- age_priors.py
AP = [(
    '''_NEST = dict(_POP_SPEC.get("nest_likelihood", {}))
''',
    '''_NEST = dict(_POP_SPEC.get("nest_likelihood", {}))
# patch_pars2 switches (default off)
NO_AGEPRIOR = _os_sk.environ.get('HOUFIN_NO_AGEPRIOR', '0') == '1'   # drop local_age_structure_regularizer
RH_ONE = _os_sk.environ.get('HOUFIN_RH_ONE', '0') == '1'             # one HYDE reporting slope (rh_q_report) for bbl + natal
NO_WSEV = _os_sk.environ.get('HOUFIN_NO_WSEV', '0') == '1'           # no regional disease-severity field (disease_w_sev = 0)
DROP_DEAD = _os_sk.environ.get('HOUFIN_DROP_DEAD', '0') == '1'       # unread coordinates leave the model
# nest_mean_delta columns whose covariate has no COUNT rows (m = 2F/B exp(X delta_m) enters only the count term):
# substrate_unknown, card (laplace_fit_diag verifies X[w_cnt > 0, col] == 0 on the loaded data and refuses otherwise)
_NEST_MEAN_DEAD = (tuple(i for i, c in enumerate(_NEST.get("covariates", [])) if c in ("substrate_unknown", "card"))
                   if DROP_DEAD else ())
''')]
AP += [(
    '''    if not GROWTH_KERNEL:   # growth_kernel: rho_K describes the (now unused) mechanistic rates
        numpyro.factor(
            "local_age_structure_regularizer",''',
    '''    if not GROWTH_KERNEL and not NO_AGEPRIOR:   # growth_kernel: rho_K describes the (now unused) mechanistic rates; patch_pars2
        numpyro.factor(
            "local_age_structure_regularizer",''')]
AP += [(
    '''    priors['disease_w_sev'] = numpyro.sample(
        "disease_w_sev", dist.Normal(0.0, sev_scale).expand([N_sev_basis])
    )
''',
    '''    priors['disease_w_sev'] = (jnp.zeros((int(N_sev_basis),)) if NO_WSEV else   # patch_pars2 HOUFIN_NO_WSEV: no site, term 0
                               numpyro.sample("disease_w_sev", dist.Normal(0.0, sev_scale).expand([N_sev_basis])))
''')]
AP += [(
    '''    priors['dispersal_logit_intercept'] = numpyro.sample("dispersal_logit_intercept", dist.Normal(2.0, 1.0 * prior_scale))
    priors['dispersal_logit_slope'] = numpyro.sample("dispersal_logit_slope", dist.Normal(4.0, 1.0 * prior_scale))
''',
    '''    if DROP_DEAD and VEIT_DEPARTURE:   # patch_pars2: unread under Veit departure (p is overwritten) -> constants, no site
        priors['dispersal_logit_intercept'] = jnp.asarray(2.0); priors['dispersal_logit_slope'] = jnp.asarray(4.0)
    else:
        priors['dispersal_logit_intercept'] = numpyro.sample("dispersal_logit_intercept", dist.Normal(2.0, 1.0 * prior_scale))
        priors['dispersal_logit_slope'] = numpyro.sample("dispersal_logit_slope", dist.Normal(4.0, 1.0 * prior_scale))
''')]
AP += [(
    '''    if _RH.get("enabled"):
        # code_mv: reporting slope on log1p human density at the recovery site (m-array 'bbl', movement records 'natal')
        for _nm in ("bbl", "natal"):''',
    '''    if _RH.get("enabled"):
        # code_mv: reporting slope on log1p human density at the recovery site (m-array 'bbl', movement records 'natal')
        if RH_ONE:   # patch_pars2: ONE slope for BBL dead recoveries and natal public reports (rh_q_bbl's prior)
            _v = _RH.get("bbl", 0.0)
            if not (isinstance(_v, dict) and _v.get("beta") is not None):
                raise ValueError("HOUFIN_RH_ONE needs report_hyde.bbl with a beta prior")
            _lo, _hi = float(_v.get("lo", -1.0)), float(_v.get("hi", 2.0))
            _q = numpyro.sample("rh_q_report", dist.Beta(float(_v["beta"][0]), float(_v["beta"][1])))
            numpyro.deterministic("report_hyde_beta_bbl", _lo + (_hi - _lo) * _q)
            numpyro.deterministic("report_hyde_beta_natal", _lo + (_hi - _lo) * _q)
        for _nm in (() if RH_ONE else ("bbl", "natal")):''')]
AP += [(
    '''            _dm = _nest_site("nest_mean_delta", dist.Normal(0.0, float(_NEST.get("mean_scale", 0.1)) * prior_scale)
                             .expand([_p]).to_event(1))
''',
    '''            if _NEST_MEAN_DEAD:   # patch_pars2 HOUFIN_DROP_DEAD: only the columns that reach the count term are sites
                _lv = [i for i in range(_p) if i not in _NEST_MEAN_DEAD]
                _dml = _nest_site("nest_mean_delta_live", dist.Normal(0.0, float(_NEST.get("mean_scale", 0.1)) * prior_scale)
                                  .expand([len(_lv)]).to_event(1))
                _dm = jnp.zeros((_p,), jnp.result_type(_dml)).at[jnp.asarray(_lv)].set(_dml)
            else:
                _dm = _nest_site("nest_mean_delta", dist.Normal(0.0, float(_NEST.get("mean_scale", 0.1)) * prior_scale)
                                 .expand([_p]).to_event(1))
''')]

# ---------------------------------------------------------------------------------------------------- laplace_fit_diag.py
LF = [(
    '''            if isinstance(_v, dict) and _v.get("beta") is not None and f"rh_q_{_nm}" not in lat_init_keys:
                _lo, _hi = float(_v.get("lo", -1.0)), float(_v.get("hi", 2.0))
                lat[f"rh_q_{_nm}"] = jnp.asarray((float(_v.get("init", 0.0)) - _lo) / (_hi - _lo))
''',
    '''            if isinstance(_v, dict) and _v.get("beta") is not None and f"rh_q_{_nm}" not in lat_init_keys:
                _lo, _hi = float(_v.get("lo", -1.0)), float(_v.get("hi", 2.0))
                lat[f"rh_q_{_nm}"] = jnp.asarray((float(_v.get("init", 0.0)) - _lo) / (_hi - _lo))
        if getattr(ap, 'RH_ONE', False):   # patch_pars2: the one slope starts like a missing rh_q_bbl (config init), unless resumed
            _v = _RHc.get("bbl", 0.0); _lo, _hi = float(_v.get("lo", -1.0)), float(_v.get("hi", 2.0))
            if 'rh_q_report' not in lat_init_keys:
                lat['rh_q_report'] = jnp.asarray((float(_v.get("init", 0.0)) - _lo) / (_hi - _lo))
            print(json.dumps(dict(stage='rh_one_init', q=float(lat['rh_q_report']), slope=_lo + (_hi - _lo) * float(lat['rh_q_report']),
                                  resumed='rh_q_report' in lat_init_keys)), flush=True)
    if getattr(ap, '_NEST_MEAN_DEAD', ()):   # patch_pars2 HOUFIN_DROP_DEAD: verify the dropped nest mean columns never reach a count row
        _Xn = np.asarray(sb.data['nest_X']); _wc = np.asarray(sb.data['nest_w_cnt']) > 0
        _bad = [int(i) for i in ap._NEST_MEAN_DEAD if np.any(_Xn[_wc][:, i] != 0)]
        if _bad:
            raise SystemExit(f'REFUSE (HOUFIN_DROP_DEAD): nest_mean_delta columns {_bad} have count rows')
        _lv = [i for i in range(_Xn.shape[-1]) if i not in ap._NEST_MEAN_DEAD]
        if 'nest_mean_delta_live' not in lat_init_keys and 'nest_mean_delta' in lat_init_keys:
            lat['nest_mean_delta_live'] = jnp.asarray(np.asarray(lat['nest_mean_delta'])[_lv])
        print(json.dumps(dict(stage='drop_dead_nest', dead_cols=list(ap._NEST_MEAN_DEAD), count_rows=int(_wc.sum()),
                              init=[float(v) for v in np.asarray(lat['nest_mean_delta_live'])])), flush=True)
'''), (
    '''    excluded = ['dispersal_logit_intercept', 'dispersal_logit_slope'] if ap.VEIT_DEPARTURE else []
''',
    '''    excluded = (['dispersal_logit_intercept', 'dispersal_logit_slope']
                if ap.VEIT_DEPARTURE and not getattr(ap, 'DROP_DEAD', False) else [])   # patch_pars2: DROP_DEAD -> not sites at all
'''), (
    '''    if a.hmc:   # NUTS on the embedded-Laplace marginal posterior (route effects integrated out per route)
''',
    '''    _DD = None
    if getattr(ap, 'DROP_DEAD', False):   # patch_pars2: unread tail slots leave the coordinate vector (held at their x0 values)
        _nfull = int(np.asarray(x0).size); _end = _nfull
        _end -= 1 if a.route_skew else 0
        _end -= (4 if a.specimen_counts else 3) if spc is not None else 0
        _dead = []
        if nat is not None:
            _end -= 2
            if a.natal_gamma_fixed is not None:               # natal.gamma_raw: gamma = --natal_gamma_fixed, no prior on the slot
                _dead.append(_end)
            if bool(getattr(ap, 'ENCOUNTER_TYPE', False)):    # natal.g_adult: records-only adult stay factor removed (no prior)
                _dead.append(_end + 1)
        _end -= ywg['n'] if ywg is not None else 0
        if ccnt is not None:
            _end -= ccnt['npar']
            if ccnt['has_gam'] and ccnt.get('gam_fixed') is not None:   # cbc_counts[3]: drift fixed, no prior on the slot
                _dead.append(_end + 3)
        _dead = sorted(_dead); _keep = np.array([i for i in range(_nfull) if i not in _dead])
        _full = jnp.asarray(np.asarray(x0, np.float64)); _keepj = jnp.asarray(_keep); _p0 = parts

        def parts(x, e_init=None, arr=None, apc=None):
            _ = (log_density, arrays, ccnt, nat, spc, ywg, crate, bbl)   # main()'s own cells (rf_jvp / element_labels read them)
            return _p0(_full.at[_keepj].set(x), e_init, arr, apc)
        parts._keep = _keep; parts._nfull = _nfull; parts._fixed = _dead
        _DD = (_full, _keepj)
        x0 = np.asarray(x0, np.float64)[_keep]
        print(json.dumps(dict(stage='drop_dead_tail', dropped=_dead, values=[float(_full[i]) for i in _dead], n_full=_nfull,
                              n=int(x0.size))), flush=True)
    if a.hmc:   # NUTS on the embedded-Laplace marginal posterior (route effects integrated out per route)
'''), (
    '''    def save(x):
        d, e = info(jnp.asarray(x)); sg = float(d['sigma'])
''',
    '''    def save(x):
        d, e = info(jnp.asarray(x)); sg = float(d['sigma'])
        if _DD is not None:   # patch_pars2: back to the full layout (dropped tail slots at their start values)
            x = np.asarray(_DD[0].at[_DD[1]].set(jnp.asarray(x)))
'''), (
    '''        vals['laplace_route_sigma'] = np.asarray(sg)
''',
    '''        vals['laplace_route_sigma'] = np.asarray(sg)
        if 'nest_mean_delta_live' in vals:   # patch_pars2: full-layout copy (dropped columns 0) for readers of nest_mean_delta
            _lv = [i for i in range(int(np.asarray(sb.data['nest_X']).shape[-1])) if i not in ap._NEST_MEAN_DEAD]
            vals['nest_mean_delta'] = np.zeros(int(np.asarray(sb.data['nest_X']).shape[-1])); vals['nest_mean_delta'][_lv] = vals['nest_mean_delta_live']
''')]

edit('src/model/age_forward.py', AF)
edit('src/model/age_priors.py', AP)
edit('research/exp/invasion_sandbox/laplace_fit_diag.py', LF)
print('patch_pars2 done')
