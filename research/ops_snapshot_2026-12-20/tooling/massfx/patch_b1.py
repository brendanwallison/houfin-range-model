"""B1 (12-08, user-approved): ONE yearly settling probability psi. Each mobile bird that survives a winter becomes a lifelong resident
with probability psi: young birds draw after their first winter, mobile adults draw again every later year. No new parameter.
Switch HOUFIN_PSI_ANNUAL=1 (default off = CAND2 exactly; needs HOUFIN_ADULT_RES=1). Apply AFTER patch_a1.py.
  prior     psi ~ Beta(3, 12) (mean .2, sd .10; Andreu & Barba 2006 Great Tit age-specific breeding dispersal, ratio .79-.84 per year;
            Winkler et al. 2004 Tree Swallow females ages 1-4, psi .16; editor 12-08)
  forward   R_new = f_post (N_new - rec) + psi [(1 - f_post)(N_new - rec) + rec]      (Methods eq. 11b/12)
  natal juveniles (multi-year records): after the natal step a recruit is resident w.p. psi; in each unobserved year the mobile part moves,
            survives, then a share psi of it becomes resident (two-state propagation)                     (eq. S44 mixture)
  adult records: resident at banding (share f_R) never moves; mobile at banding moves in its first year, then draws psi each year
  BBL m-array chain (backward): continuation value after a mobile year = psi G0 + (1 - psi) G_mobile
  adult population-leaving prior (POP_LEAVE): the mobile share is 1 - Rbar, Rbar = the forward's breeder-weighted year-end resident share
            over the rate's cells (native core / outside), 2010-2025, as A1 (weights stop-gradient; gradient through psi kept); the pre-forward
            (1 - psi) factor is skipped and the prior is applied after the forward (with A1's r when HOUFIN_LEAVE_REAL=1).
usage: python patch_b1.py <code_root>"""
import sys
from pathlib import Path
R = Path(sys.argv[1])


def rep(s, old, new, n=1):
    k = s.count(old); assert k == n, (old[:90], k); return s.replace(old, new)


# ---------------------------------------------------------------- age_priors.py
p = R / 'src/model/age_priors.py'; s = p.read_text()
assert 'LEAVE_REAL' in s, 'apply patch_a1.py first'
if 'PSI_ANNUAL' not in s:
    s = rep(s, "ADULT_RES_BETA = (14.0, 6.0)\n",
            "PSI_ANNUAL = _os_sk.environ.get('HOUFIN_PSI_ANNUAL', '0') == '1'   # B1 (12-08): one yearly settling probability psi\n"
            "ADULT_RES_BETA = (3.0, 12.0) if PSI_ANNUAL else (14.0, 6.0)\n")
    # pre-forward population factors: skipped under PSI_ANNUAL (mobile share is 1 - Rbar, applied after the forward)
    s = rep(s, """                if POP_LEAVE_PRIOR and _ak == 'ad':   # patch_popleave 12-04: the prior is on ALL adults, L_pop = (1 - psi) L_mobile;
                    # density IG(L_pop; a, b) as a factor on (L_mobile, psi) beside psi's Beta(14, 6); no Jacobian (prior on a derived quantity)
                    _Lp = numpyro.deterministic('else_leave_pop_ad', (1.0 - _res_in) * _Lo)""",
            """                if POP_LEAVE_PRIOR and _ak == 'ad' and PSI_ANNUAL:   # B1: (1 - Rbar) after the forward
                    _A1X[('out', _ak)] = (_Lo, _ea, _eb, True)
                elif POP_LEAVE_PRIOR and _ak == 'ad':   # patch_popleave 12-04: the prior is on ALL adults, L_pop = (1 - psi) L_mobile;
                    # density IG(L_pop; a, b) as a factor on (L_mobile, psi) beside psi's Beta(14, 6); no Jacobian (prior on a derived quantity)
                    _Lp = numpyro.deterministic('else_leave_pop_ad', (1.0 - _res_in) * _Lo)""")
    s = rep(s, """                if POP_LEAVE_PRIOR and _ak == 'ad':   # patch_popleave 12-04: the prior is on ALL adults, L_pop = (1 - psi) L_mobile;
                    # density IG(L_pop; a, b) as a factor on (L_mobile, psi) beside psi's Beta(14, 6); no Jacobian (prior on a derived quantity)
                    _Lp = numpyro.deterministic('native_leave_pop_ad', (1.0 - _res_in) * _L)""",
            """                if POP_LEAVE_PRIOR and _ak == 'ad' and PSI_ANNUAL:   # B1: (1 - Rbar) after the forward
                    _A1X[('nat', _ak)] = (_L, _al, _be, True)
                elif POP_LEAVE_PRIOR and _ak == 'ad':   # patch_popleave 12-04: the prior is on ALL adults, L_pop = (1 - psi) L_mobile;
                    # density IG(L_pop; a, b) as a factor on (L_mobile, psi) beside psi's Beta(14, 6); no Jacobian (prior on a derived quantity)
                    _Lp = numpyro.deterministic('native_leave_pop_ad', (1.0 - _res_in) * _L)""")
    # the records made by patch_a1 carry a 4th field (needs the resident share)
    s = rep(s, "                _A1X[('out', _ak)] = (_Lo, _ea, _eb)\n", "                _A1X[('out', _ak)] = (_Lo, _ea, _eb, False)\n")
    s = rep(s, "                    _A1X[('out', _ak)] = (_Lp, _ea, _eb)\n", "                    _A1X[('out', _ak)] = (_Lp, _ea, _eb, False)\n")
    s = rep(s, "                _A1X[('nat', _ak)] = (_L, _al, _be)\n", "                _A1X[('nat', _ak)] = (_L, _al, _be, False)\n")
    s = rep(s, "                    _A1X[('nat', _ak)] = (_Lp, _al, _be)\n", "                    _A1X[('nat', _ak)] = (_Lp, _al, _be, False)\n")
    # post-forward block: run under either switch; X -> (1 - Rbar) X when needed; r only under LEAVE_REAL
    s = rep(s, "    if LEAVE_REAL:   # A1 exact (12-08), see patch_a1.py\n        if natk_in is None or len(_A1X) != 4:",
            "    if LEAVE_REAL or (PSI_ANNUAL and POP_LEAVE_PRIOR):   # A1 exact (12-08, patch_a1.py) / B1 resident share (patch_b1.py)\n        if natk_in is None or len(_A1X) != 4:")
    s = rep(s, """        for (_rg, _ak), (_X, _ia, _ib) in sorted(_A1X.items()):
            _kr_, _ed, _ww = _KK[_rg][_ak]""", """        for (_rg, _ak), (_X0, _ia, _ib, _needR) in sorted(_A1X.items()):
            _X = _X0
            if _needR:   # B1: population leaving = (1 - Rbar) x mobile leaving; Rbar = breeder-weighted year-end resident share
                _ws = _Wt * _sets[_rg][None]
                _Rbar = numpyro.deterministic(f'resident_share_{_rg}', jnp.sum(_ws * _sim[3][_sel]) / jnp.maximum(jnp.sum(_ws), 1e-300))
                _X = numpyro.deterministic(f'leave_pop_{_rg}_ad', (1.0 - _Rbar) * _X0)
            if not LEAVE_REAL:
                _a1.append(dist.InverseGamma(_ia, _ib).log_prob(jnp.maximum(_X, 1e-9)) - dist.InverseGamma(_ia, _ib).log_prob(jnp.maximum(_X0, 1e-9)))
                continue
            _kr_, _ed, _ww = _KK[_rg][_ak]""")
    s = rep(s, """            _a1.append(dist.InverseGamma(_ia, _ib).log_prob(jnp.maximum(_Xr, 1e-9)) - dist.InverseGamma(_ia, _ib).log_prob(jnp.maximum(_X, 1e-9)))""",
            """            _a1.append(dist.InverseGamma(_ia, _ib).log_prob(jnp.maximum(_Xr, 1e-9)) - dist.InverseGamma(_ia, _ib).log_prob(jnp.maximum(_X0, 1e-9)))""")
    p.write_text(s)

# ---------------------------------------------------------------- age_forward.py
p = R / 'src/model/age_forward.py'; s = p.read_text()
if 'PSI_ANNUAL' not in s:
    s = rep(s, "SETTLE_FORCE_OFF = os.environ.get('HOUFIN_SETTLE_OFF', '0') == '1'",
            "PSI_ANNUAL = os.environ.get('HOUFIN_PSI_ANNUAL', '0') == '1'      # B1 (12-08): mobile adults draw psi every year\n"
            "SETTLE_FORCE_OFF = os.environ.get('HOUFIN_SETTLE_OFF', '0') == '1'")
    s = rep(s, """                _Rn = _fpost * (N_a_new - _rec) + adult_resident * _rec""",
            """                _Rn = (_fpost * (N_a_new - _rec) + adult_resident * ((1.0 - _fpost) * (N_a_new - _rec) + _rec) if PSI_ANNUAL
                       else _fpost * (N_a_new - _rec) + adult_resident * _rec)""")
    p.write_text(s)

# ---------------------------------------------------------------- natal_lik.py
p = R / 'research/exp/invasion_sandbox/natal_lik.py'; s = p.read_text()
if 'PSI_ANNUAL' not in s:
    s = rep(s, "def _imv_propagate(m0, SS, t0, T, pa_all, step):", '''def _imv_propagate2(r0, m0, SS, t0, T, pa_all, step_res, step_mob, psi):
    """B1 (HOUFIN_PSI_ANNUAL): two-state carry of resident r and mobile m mass through the unobserved years; each year the mobile part
    moves and survives (step_mob), the resident part stays and survives (step_res), then a share psi of the moved mobile mass becomes
    resident. Returns r + m (same record ordering rules as _imv_propagate)."""
    idx = SS['imv_idx']
    if idx.size == 0 or SS['gap_max'] <= 1:
        return r0 + m0
    gnp = np.asarray(SS['gap_np'])
    order = idx[np.argsort(-gnp[idx], kind='stable')]
    go = gnp[order]
    r = r0[order]; m = m0[order]; tt = t0[order]
    for y in range(1, int(go.max())):
        k = int((go > y).sum())
        ty = jnp.clip(tt[:k] + y, 0, T - 1)
        mm = step_mob(m[:k], pa_all[ty], ty); rr = step_res(r[:k], pa_all[ty], ty)
        r = jnp.concatenate([rr + psi * mm, r[k:]], 0)
        m = jnp.concatenate([(1.0 - psi) * mm, m[k:]], 0)
    return (r0 + m0).at[order].set(r + m)


def _imv_propagate(m0, SS, t0, T, pa_all, step):''')
    s = rep(s, """    if intermediate_moves and 'res_frac_grid' in trace:   # residents: recruits are resident with prob. rho (never depart)
        _rho = g('adult_res_rho')
        arr = (_rho""", """    if intermediate_moves and 'res_frac_grid' in trace and _PSI_ANNUAL():   # B1: recruits draw psi, mobile birds draw every year
        _rho = g('adult_res_rho')
        arr = _imv_propagate2(_rho * arr, (1.0 - _rho) * arr, S, t, T, _pa_all, lambda m_, pa_, ty_: m_ * Sa[ty_], _imv_step, _rho)
    elif intermediate_moves and 'res_frac_grid' in trace:   # residents: recruits are resident with prob. rho (never depart)
        _rho = g('adult_res_rho')
        arr = (_rho""")
    s = rep(s, """            arr_a = _imv_propagate(arr_a, A, ta, T, _pa_ad, _imv_step)
        if 'res_frac_grid' in trace:""", """            if 'res_frac_grid' in trace and _PSI_ANNUAL():   # B1: the mobile-at-banding bird draws psi after each year it moved
                _rho_a = g('adult_res_rho')
                arr_a = _imv_propagate2(_rho_a * arr_a, (1.0 - _rho_a) * arr_a, A, ta, T, _pa_ad, lambda m_, pa_, ty_: m_ * Sa[ty_], _imv_step, _rho_a)
            else:
                arr_a = _imv_propagate(arr_a, A, ta, T, _pa_ad, _imv_step)
        if 'res_frac_grid' in trace:""")
    s = rep(s, "def _census_fields(Na, Nj, rows, cols, census, trace):", '''def _PSI_ANNUAL():
    import os as _os_b1
    return _os_b1.environ.get('HOUFIN_PSI_ANNUAL', '0') == '1'


def _census_fields(Na, Nj, rows, cols, census, trace):''')
    p.write_text(s)

# ---------------------------------------------------------------- laplace_fit_diag.py (BBL m-array chain, backward)
p = R / 'research/exp/invasion_sandbox/laplace_fit_diag.py'; s = p.read_text()
if 'PSI_ANNUAL' not in s:
    s = rep(s, """        _G0 = G
        out = []
        for j in range(1, bbl['jmax'] + 1):
            t = jnp.clip(ST - j + 1, 1, T - 1); p = pa[t][:, None, :]                        # (nS, 1, NL)
""", """        _G0 = G
        out = []
        _psiA = (os.environ.get('HOUFIN_PSI_ANNUAL', '0') == '1') and ('res_frac_grid' in trace)   # B1 (12-08)
        for j in range(1, bbl['jmax'] + 1):
            t = jnp.clip(ST - j + 1, 1, T - 1); p = pa[t][:, None, :]                        # (nS, 1, NL)
            if _psiA and j >= 2:   # B1: after a mobile year the bird is resident (stay-put value G0) w.p. psi
                _ps = trace['adult_res_rho']['value']
                G = _ps * _G0 + (1. - _ps) * G
""")
    p.write_text(s)
print('B1 patched', R)

# start of each run (spin-up and main): resident share = the stationary share under the annual rule at the first year's adult survival,
# Rbar = sum_a (1 - Sa) Sa^(a-1) [1 - (1 - psi)^a] = 1 - (1 - psi)(1 - Sa) / (1 - Sa (1 - psi))   (psi .2, Sa .5 -> 1/3)
p = R / 'src/model/age_forward.py'; s = p.read_text()
if 'stationary share under the annual rule' not in s:
    s = rep(s, """        (adult_resident * init_N_a,) if adult_resident is not None else ())
    _outs = lax.scan(checkpointed_step, _init, jnp.arange(time))[1]""", """        ((_res_init_share(adult_resident, Sa_flat[0], land_rows, land_cols, init_N_a) if PSI_ANNUAL else adult_resident) * init_N_a,)
        if adult_resident is not None else ())
    _outs = lax.scan(checkpointed_step, _init, jnp.arange(time))[1]""")
    s = rep(s, "def forward_sim_age_structured(", '''def _res_init_share(psi, Sa0, land_rows, land_cols, like):
    """B1: stationary share under the annual rule at the first year's adult survival (stationary share under the annual rule)."""
    sa = jnp.zeros_like(like).at[land_rows, land_cols].set(jnp.clip(Sa0, 0.0, 1.0 - 1e-9))
    return 1.0 - (1.0 - psi) * (1.0 - sa) / (1.0 - sa * (1.0 - psi))


def forward_sim_age_structured(''')
    p.write_text(s)
print('B1 init share inserted')
