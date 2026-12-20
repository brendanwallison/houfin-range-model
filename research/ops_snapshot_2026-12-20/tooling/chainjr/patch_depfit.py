# patch_depfit 12-18 (ledger 1096, user-approved test): fitness-dependent departure form 'fitlogis'.
#   p = sigmoid(logit c + DD_age (min(x, 20) - x0) - b log g),  g = Sa + Sj Fmax / (1 + c_bh crowding(A/K))  (Allee excluded),
#   local expected per-capita growth at the breeder census, clipped to |log g| <= 5. DD_age from HOUFIN_DEP_FIT_DD_JUV/_AD
#   (default 0 = pure replacement of the density logistic; set to the fitted logis slopes with b = 0 for the identity check).
#   Switch: HOUFIN_DEP_FIT=1 (needed for the extra trace sites dep_fit_F / dep_fit_c); form selected in the overlay.
#   Every departure evaluation is patched: forward (3 calls), natal juvenile + adult (imv, frozen), BBL m-array, leave priors.
import sys, re
root = sys.argv[1]
def patch(path, pairs):
    s = open(path, encoding='utf-8', newline='').read()
    for old, new, n in pairs:
        c = s.count(old)
        assert c == n, (path, old[:70], c, n)
        s = s.replace(old, new)
    open(path, 'w', encoding='utf-8', newline='').write(s); print('patched', path)

AF = root + '/src/model/age_forward.py'
patch(AF, [
    ("'colage': ('c', 'b'), 'logis': ('c', 'b')}",
     "'colage': ('c', 'b'), 'logis': ('c', 'b'), 'fitlogis': ('c', 'b')}", 1),
    ("    return DEPF_X0 if form == 'logis' else 1.0",
     "    return DEPF_X0 if form in ('logis', 'fitlogis') else 1.0", 1),
    ("def depf_p(form, x, p1, p2, unmated=None):",
     "DEP_FIT = _os_dc.environ.get('HOUFIN_DEP_FIT', '0') == '1'   # patch_depfit 12-18\n"
     "DEP_FIT_DD = {'juv': float(_os_dc.environ.get('HOUFIN_DEP_FIT_DD_JUV', '0') or 0), 'ad': float(_os_dc.environ.get('HOUFIN_DEP_FIT_DD_AD', '0') or 0)}\n"
     "DEP_FIT_CLIP = 5.0\n"
     "def fit_logg(Sa, Sj, Fmax, c, Nc, K):\n"
     "    \"\"\"patch_depfit: log local expected per-capita growth at breeder census Nc (Allee excluded), clipped.\"\"\"\n"
     "    from src.model.density_regulation import crowding_argument as _ca\n"
     "    g = Sa + Sj * Fmax / (1.0 + c * _ca(jnp.maximum(Nc, 0.0) / jnp.maximum(K, 1e-12)))\n"
     "    return jnp.clip(jnp.log(jnp.maximum(g, 1e-6)), -DEP_FIT_CLIP, DEP_FIT_CLIP)\n"
     "def depf_p(form, x, p1, p2, unmated=None, age=None):", 1),
    ("    elif form == 'ceiling':   # code_mv 2026-11-13",
     "    elif form == 'fitlogis':  # patch_depfit 12-18: unmated carries log g (0 = replacement fitness when absent)\n"
     "        _lc = jnp.log(jnp.clip(p1, 1e-6, 1 - 1e-6)) - jnp.log1p(-jnp.clip(p1, 1e-6, 1 - 1e-6))\n"
     "        _dd = DEP_FIT_DD[age] if age is not None else 0.0\n"
     "        _lg = jnp.zeros_like(x) if unmated is None else unmated\n"
     "        p = jnn.sigmoid(_lc + _dd * (jnp.minimum(x, 20.0) - DEPF_X0) - p2 * _lg)\n"
     "    elif form == 'ceiling':   # code_mv 2026-11-13", 1),
    # dispersal step: new kwarg, used in the DEPF branch
    ("    juvenile_departure_z=None,\n",
     "    juvenile_departure_z=None,\n    fitness_log=None,\n", 1),
    ("        p_total = depf_p(DEPF_JUV, _x, _pv[0], _pv[1], juvenile_departure_z if DEPF_JUV == 'colage' else _u)\n"
     "        p_adult = depf_p(DEPF_AD, _x, _pv[2], _pv[3], _u)",
     "        if DEPF_JUV == 'fitlogis' or DEPF_AD == 'fitlogis':   # patch_depfit\n"
     "            if fitness_log is None:\n"
     "                raise ValueError('fitlogis departure needs fitness_log (HOUFIN_DEP_FIT=1)')\n"
     "        p_total = depf_p(DEPF_JUV, _x, _pv[0], _pv[1], fitness_log if DEPF_JUV == 'fitlogis' else (juvenile_departure_z if DEPF_JUV == 'colage' else _u), age='juv')\n"
     "        p_adult = depf_p(DEPF_AD, _x, _pv[2], _pv[3], fitness_log if DEPF_AD == 'fitlogis' else _u, age='ad')", 1),
    # forward step: pass log g to the three base-path calls (main, per-piece, per-piece native)
    ("            juvenile_departure_z=(None if Z_COLAGE_LAND is None else zero_grid.at[land_rows, land_cols].set(Z_COLAGE_LAND[t])),\n        )",
     "            juvenile_departure_z=(None if Z_COLAGE_LAND is None else zero_grid.at[land_rows, land_cols].set(Z_COLAGE_LAND[t])),\n"
     "            fitness_log=(fit_logg(Sa_g, Sj_g, Fmax_g, c_g, N_a, K_g) if DEP_FIT else None),\n        )", 1),
    ("                juvenile_departure_z=(None if Z_COLAGE_LAND is None else zero_grid.at[land_rows, land_cols].set(Z_COLAGE_LAND[t])),\n"
     "                return_pieces=True, origin_scale=(None if native_kernels is None else 1.0 - _nk_iota))",
     "                juvenile_departure_z=(None if Z_COLAGE_LAND is None else zero_grid.at[land_rows, land_cols].set(Z_COLAGE_LAND[t])),\n"
     "                fitness_log=(fit_logg(Sa_g, Sj_g, Fmax_g, c_g, N_a, K_g) if DEP_FIT else None),\n"
     "                return_pieces=True, origin_scale=(None if native_kernels is None else 1.0 - _nk_iota))", 1),
    ("                    juvenile_departure_z=(None if Z_COLAGE_LAND is None else zero_grid.at[land_rows, land_cols].set(Z_COLAGE_LAND[t])),\n"
     "                    return_pieces=True, origin_scale=_nk_iota)",
     "                    juvenile_departure_z=(None if Z_COLAGE_LAND is None else zero_grid.at[land_rows, land_cols].set(Z_COLAGE_LAND[t])),\n"
     "                    fitness_log=(fit_logg(Sa_g, Sj_g, Fmax_g, c_g, N_a, K_g) if DEP_FIT else None),\n"
     "                    return_pieces=True, origin_scale=_nk_iota)", 1),
])

AP = root + '/src/model/age_priors.py'
patch(AP, [
    ("            if _elseL and _f not in ('const', 'negdd', 'colage', 'logis'):   # patch_ddlogis",
     "            if _elseL and _f not in ('const', 'negdd', 'colage', 'logis', 'fitlogis'):   # patch_ddlogis; patch_depfit", 1),
    ("            _dj = _afm.depf_p(_afm.DEPF_JUV, _one, s_j_in[0], s_j_in[1], jnp.zeros(()) if _afm.DEPF_JUV == 'colage' else None)   # patch_colage1125b\n"
     "            _da = _afm.depf_p(_afm.DEPF_AD, _one, s_j_in[2], s_j_in[3])",
     "            _dj = _afm.depf_p(_afm.DEPF_JUV, _one, s_j_in[0], s_j_in[1], jnp.zeros(()) if _afm.DEPF_JUV == 'colage' else None, age='juv')   # patch_colage1125b\n"
     "            _da = _afm.depf_p(_afm.DEPF_AD, _one, s_j_in[2], s_j_in[3], age='ad')", 1),
    ("    _sim = _run_forward(process_noise, _F_sim, _nest_arg=True)",
     "    if _afm.DEP_FIT:   # patch_depfit: the rates the forward's departure index reads, for the record likelihoods\n"
     "        numpyro.deterministic('dep_fit_F', _F_sim); numpyro.deterministic('dep_fit_c', c_flat)\n"
     "    _sim = _run_forward(process_noise, _F_sim, _nest_arg=True)", 1),
])

NL = root + '/research/exp/invasion_sandbox/natal_lik.py'
patch(NL, [
    # log g once per call, from the RAW (pre-disease) rates the forward reads, census at t - 1, rates at t
    ("    def rho_of(S):\n",
     "    _LGJ = _LGA = None\n"
     "    if census == 'cfg' and 'dep_fit_F' in trace:   # patch_depfit 12-18\n"
     "        from src.model import age_forward as _afg\n"
     "        _pT = jnp.clip(jnp.arange(T) - 1, 0, T - 1)\n"
     "        _rr = [land(_n, raw=True) for _n in ('Sa_flat', 'Sj_flat', 'dep_fit_F', 'dep_fit_c')]\n"
     "        _LGJ = _afg.fit_logg(*_rr, Ntot[_pT], K); _LGA = _afg.fit_logg(*_rr, Ntot_ad[_pT], K)\n"
     "    def rho_of(S):\n", 1),
    ("def _imv_setup(trace, g, cache, T, Ntot_ad, K, Sa, scale, dc, sdest, Qa_land=None, bs_ctx=None, Qa_land_n=None):",
     "def _imv_setup(trace, g, cache, T, Ntot_ad, K, Sa, scale, dc, sdest, Qa_land=None, bs_ctx=None, Qa_land_n=None, lg_all=None):", 1),
    ("        pa_all = _af.depf_p(_af.DEPF_AD, Nc / jnp.maximum(K, 1e-6), _pv[2], _pv[3], _u) * scale[None, :]\n"
     "        if getattr(_af, 'DEP_NATIVE_ALT', False): pa_all = _af.dep_native(_af.depf_p(_af.DEPF_AD, Nc / jnp.maximum(K, 1e-6), _pv[2], _pv[3], _u), scale[None, :], _af.DEPF_AD, _pv[2], _pv[3])   # patch_deplogit",
     "        if _af.DEPF_AD == 'fitlogis':   # patch_depfit\n"
     "            if lg_all is None: raise ValueError('fitlogis: imv needs log g (HOUFIN_DEP_FIT=1)')\n"
     "            _u = lg_all\n"
     "        pa_all = _af.depf_p(_af.DEPF_AD, Nc / jnp.maximum(K, 1e-6), _pv[2], _pv[3], _u, age='ad') * scale[None, :]\n"
     "        if getattr(_af, 'DEP_NATIVE_ALT', False): pa_all = _af.dep_native(_af.depf_p(_af.DEPF_AD, Nc / jnp.maximum(K, 1e-6), _pv[2], _pv[3], _u, age='ad'), scale[None, :], _af.DEPF_AD, _pv[2], _pv[3])   # patch_deplogit", 1),
    ("                                        Qa_land_n=(land('Qa_flat_n') if 'Qa_flat_n' in trace else None))",
     "                                        Qa_land_n=(land('Qa_flat_n') if 'Qa_flat_n' in trace else None), lg_all=_LGA)", 1),
    ("        if _af.DEPF_JUV == 'colage':   # patch_colage1125: the record's origin cell-year colonisation age\n"
     "            _u = _af.Z_COLAGE_LAND[t, c]\n"
     "        p = _af.depf_p(_af.DEPF_JUV, _Nc / jnp.maximum(_Kc, 1e-6), _pv[0], _pv[1], _u) * scale_j[c]\n"
     "        if getattr(_af, 'DEP_NATIVE_ALT', False): p = _af.dep_native(_af.depf_p(_af.DEPF_JUV, _Nc / jnp.maximum(_Kc, 1e-6), _pv[0], _pv[1], _u), scale_j[c], _af.DEPF_JUV, _pv[0], _pv[1])   # patch_deplogit",
     "        if _af.DEPF_JUV == 'colage':   # patch_colage1125: the record's origin cell-year colonisation age\n"
     "            _u = _af.Z_COLAGE_LAND[t, c]\n"
     "        if _af.DEPF_JUV == 'fitlogis':   # patch_depfit: log g at the record's origin cell-year\n"
     "            if _LGJ is None: raise ValueError('fitlogis: natal juveniles need log g (HOUFIN_DEP_FIT=1)')\n"
     "            _u = _LGJ[t, c]\n"
     "        p = _af.depf_p(_af.DEPF_JUV, _Nc / jnp.maximum(_Kc, 1e-6), _pv[0], _pv[1], _u, age='juv') * scale_j[c]\n"
     "        if getattr(_af, 'DEP_NATIVE_ALT', False): p = _af.dep_native(_af.depf_p(_af.DEPF_JUV, _Nc / jnp.maximum(_Kc, 1e-6), _pv[0], _pv[1], _u, age='juv'), scale_j[c], _af.DEPF_JUV, _pv[0], _pv[1])   # patch_deplogit", 1),
    ("            pa = _af.depf_p(_af.DEPF_AD, _fx[0], _pv[2], _pv[3], _fx[1]) * scale_a[ca]; sa_t = Sa[ta]\n"
     "            if getattr(_af, 'DEP_NATIVE_ALT', False): pa = _af.dep_native(_af.depf_p(_af.DEPF_AD, _fx[0], _pv[2], _pv[3], _fx[1]), scale_a[ca], _af.DEPF_AD, _pv[2], _pv[3])   # patch_deplogit",
     "            pa = _af.depf_p(_af.DEPF_AD, _fx[0], _pv[2], _pv[3], _fx[1], age='ad') * scale_a[ca]; sa_t = Sa[ta]\n"
     "            if getattr(_af, 'DEP_NATIVE_ALT', False): pa = _af.dep_native(_af.depf_p(_af.DEPF_AD, _fx[0], _pv[2], _pv[3], _fx[1], age='ad'), scale_a[ca], _af.DEPF_AD, _pv[2], _pv[3])   # patch_deplogit", 1),
    ("        return _np.stack([_np.asarray(_Nc / jnp.maximum(_Kc, 1e-6)), _np.asarray(_af.depf_unmated(_Nc, _Kc, _ag, _ar))])",
     "        if _af.DEPF_AD == 'fitlogis':   # patch_depfit: frozen log g at each adult record (raw rates, as the forward)\n"
     "            _rs = []\n"
     "            for _n in ('Sa_flat', 'Sj_flat', 'dep_fit_F', 'dep_fit_c'):\n"
     "                _v = jnp.reshape(g(_n), (T, -1)); _v = _v[:, sel] if _v.shape[1] != NL else _v; _rs.append(_v[ta, ca])\n"
     "            _u2 = _af.fit_logg(*_rs, _Nc, _Kc)\n"
     "        else:\n"
     "            _u2 = _af.depf_unmated(_Nc, _Kc, _ag, _ar)\n"
     "        return _np.stack([_np.asarray(_Nc / jnp.maximum(_Kc, 1e-6)), _np.asarray(_u2)])", 1),
])

LF = root + '/research/exp/invasion_sandbox/laplace_fit_diag.py'
patch(LF, [
    ("                  if _af.DEPF_AD == 'ushape' else None)\n            pa = _af.depf_p(_af.DEPF_AD, x, _pv[2], _pv[3], _u)",
     "                  if _af.DEPF_AD == 'ushape' else None)\n"
     "            if _af.DEPF_AD == 'fitlogis':   # patch_depfit: log g at the BBL cells, raw rates as the forward\n"
     "                _rs = []\n"
     "                for _n in ('Sa_flat', 'Sj_flat', 'dep_fit_F', 'dep_fit_c'):\n"
     "                    _v = jnp.reshape(trace[_n]['value'], (T, -1)); _rs.append(_v if _v.shape[1] == len(R_) else _v[:, bbl['sel']])\n"
     "                _u = _af.fit_logg(*_rs, Aprev, K_)\n"
     "            pa = _af.depf_p(_af.DEPF_AD, x, _pv[2], _pv[3], _u, age='ad')", 1),
])
print('done')
