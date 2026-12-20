"""patch_natk (12-04, user: separate juvenile and adult kernels for the native range vs elsewhere, prior belief they are the same).
HOUFIN_NATK=1 (default off). Native mean distance = introduced mean x exp(delta_g), delta_g = d_common + d_age_g,
d_common ~ N(0, HOUFIN_NATK_SD_COMMON=.2), d_age ~ N(0, HOUFIN_NATK_SD_AGE=.1); shapes shared; native juvenile/adult
leaver gm-ratio prior as the introduced one. A bird leaving cell o moves by iota(o) k_nat + (1 - iota(o)) k_int,
iota = the native departure taper weight (1 on the pre-1970 range, 0 beyond 432 km). Journey survival through each set's
own path kernels; native leaving -> departure through the native own-cell share; banding (natal, intermediate moves,
BBL chain) mixed by the origin's iota exactly as the forward. Usage: python patch_natk.py TREE"""
import sys, re
D = sys.argv[1]

def sub(path, old, new, count=1):
    p = f"{D}/{path}"; t = open(p, encoding='utf-8').read()
    n = t.count(old)
    assert n == count, (path, n, old[:120])
    t = t.replace(old, new)
    open(p, 'w', encoding='utf-8').write(t)

AP = 'src/model/age_priors.py'; AF = 'src/model/age_forward.py'
NL = 'research/exp/invasion_sandbox/natal_lik.py'; LF = 'research/exp/invasion_sandbox/laplace_fit_diag.py'

# ---------------- age_priors ----------------
sub(AP, "ADULT_RES_BETA = (14.0, 6.0)\n",
"""ADULT_RES_BETA = (14.0, 6.0)
# patch_natk (12-04; default off): native-range juvenile and adult kernels = introduced x exp(delta)
NATK = _os_sk.environ.get('HOUFIN_NATK', '0') == '1'
NATK_SD = (float(_os_sk.environ.get('HOUFIN_NATK_SD_COMMON', '0.2')), float(_os_sk.environ.get('HOUFIN_NATK_SD_AGE', '0.1')))
""")

# native mean distances (after the bounded mean priors)
sub(AP, """            numpyro.factor("lk_ratio_prior", -0.5 * (jnp.minimum(lr, 0.0) / rsd) ** 2)
    memb = jnp.asarray(_LKT['memb'])""",
"""            numpyro.factor("lk_ratio_prior", -0.5 * (jnp.minimum(lr, 0.0) / rsd) ** 2)
    s_n = None
    if NATK:   # patch_natk: native mean distance = introduced x exp(d_common + d_age), shapes shared
        if mode not in ('L1', 'L2') or (_LK.get("short_mix") or {}).get("enabled"):
            raise NotImplementedError("patch_natk needs learned_kernel mode L1/L2 and no short_mix")
        from jax.scipy.special import gammaln as _gln
        _dcm = numpyro.sample("natk_dlog_common", dist.Normal(0.0, NATK_SD[0]))
        _dag = {k: numpyro.sample(f"natk_dlog_{k}", dist.Normal(0.0, NATK_SD[1])) for k in ('juv', 'ad')}
        s_n = {}
        for k in ('juv', 'ad'):
            _dn = numpyro.deterministic(f"natk_mean_km_{k}", dbar[k] * jnp.exp(_dcm + _dag[k]))
            _an = float(base[k][0]) * jnp.exp(ta[k])
            s_n[k] = jnp.log(_dn * jnp.exp(_gln(1.0 / _an) - _gln(2.0 / _an)) / float(base[k][1]))
        if rsd > 0:
            numpyro.factor("natk_ratio_prior", -0.5 * (jnp.minimum(_dag['juv'] - _dag['ad'] + jnp.log(dbar['juv'] / dbar['ad']), 0.0) / rsd) ** 2)
    memb = jnp.asarray(_LKT['memb'])""")

sub(AP, """        ms[k] = _lk_master(a, logb)
    numpyro.deterministic("lk_logb_juv", jnp.log(float(base['juv'][1])) + s['juv'])""",
"""        ms[k] = _lk_master(a, logb)
    ms_n = None if s_n is None else {k: _lk_master(float(base[k][0]) * jnp.exp(ta[k]), jnp.log(float(base[k][1])) + s_n[k]) for k in ('juv', 'ad')}
    numpyro.deterministic("lk_logb_juv", jnp.log(float(base['juv'][1])) + s['juv'])""")

# gm-ratio prior for the native pair too
sub(AP, """        _lr = jnp.log(_gm['juv'] / _gm['ad'])
        numpyro.factor("leaver_gm_ratio_prior", -0.5 * ((_lr - float(_GMR.get("mean", 0.6931471805599453))) / float(_GMR.get("sd", 0.7))) ** 2)""",
"""        _lr = jnp.log(_gm['juv'] / _gm['ad'])
        numpyro.factor("leaver_gm_ratio_prior", -0.5 * ((_lr - float(_GMR.get("mean", 0.6931471805599453))) / float(_GMR.get("sd", 0.7))) ** 2)
        if ms_n is not None:   # patch_natk: the same age-ratio prior within the native range
            _gmn = {}
            for _k in ('juv', 'ad'):
                _m = jnp.where(_off, ms_n[_k], 0.0)
                _gmn[_k] = numpyro.deterministic(f"natk_gm_leaver_km_{_k}", jnp.exp(jnp.sum(_m * _logd) / jnp.maximum(jnp.sum(_m), 1e-300)))
            numpyro.factor("natk_leaver_gm_ratio_prior", -0.5 * ((jnp.log(_gmn['juv'] / _gmn['ad']) - float(_GMR.get("mean", 0.6931471805599453))) / float(_GMR.get("sd", 0.7))) ** 2)""")

sub(AP, """    return dict(juv=jnp.fft.fft2(jr).astype(cdt), juve=je.astype(edt),
                ad=jnp.fft.fft2(ms['ad']).astype(cdt), ade=ade.astype(adt),
                juv_logb=_zd_key, juv_real=jr, ad_pieces_real=memb.astype(jnp.float64) * ms['ad'][None],
                own_juv=ms['juv'][0, 0], own_ad=ms['ad'][0, 0])   # code_prior 11-18: own-cell share of each unit-mass master""",
"""    _out = dict(juv=jnp.fft.fft2(jr).astype(cdt), juve=je.astype(edt),
                ad=jnp.fft.fft2(ms['ad']).astype(cdt), ade=ade.astype(adt),
                juv_logb=_zd_key, juv_real=jr, ad_pieces_real=memb.astype(jnp.float64) * ms['ad'][None],
                own_juv=ms['juv'][0, 0], own_ad=ms['ad'][0, 0])   # code_prior 11-18: own-cell share of each unit-mass master
    if ms_n is not None:   # patch_natk: the native set, built exactly as the introduced one
        jr_n = memb.astype(jnp.float64) * ms_n['juv'][None]
        if PATH_FINE:
            _jr12n = jnp.asarray(_LKT['memb_orig'], jnp.float64) * ms_n['juv'][None]
            je_n = fine_edges(edges(_jr12n), _jr12n[:, 0, 0], FINE_PARENT)
        else:
            je_n = edges(jr_n)
        ade_n = edges(ms_n['ad'][None])[0]
        numpyro.deterministic("lk_juv_real_n", jr_n); numpyro.deterministic("lk_juv_edge_n", je_n)
        numpyro.deterministic("lk_ad_real_n", ms_n['ad'][None]); numpyro.deterministic("lk_ad_edge_n", ade_n[None])
        numpyro.deterministic("natk_own_juv", ms_n['juv'][0, 0]); numpyro.deterministic("natk_own_ad", ms_n['ad'][0, 0])
        _out.update(juv_n=jnp.fft.fft2(jr_n).astype(cdt), juve_n=je_n.astype(edt), ad_n=jnp.fft.fft2(ms_n['ad']).astype(cdt),
                    ade_n=ade_n.astype(adt), juv_real_n=jr_n, ad_pieces_real_n=memb.astype(jnp.float64) * ms_n['ad'][None],
                    own_juv_n=ms_n['juv'][0, 0], own_ad_n=ms_n['ad'][0, 0])
    return _out""")

# path op: site-name suffix
sub(AP, "def _lk_pathop(data, lkc):", "def _lk_pathop(data, lkc, sfx=''):")
sub(AP, 'numpyro.deterministic(f"pathop_min_share_{tag}", jnp.min(share))', 'numpyro.deterministic(f"pathop_min_share_{tag}{sfx}", jnp.min(share))')
sub(AP, """    _pcpk_in = None   # patch_pcpk1125
    if _PCPK.get("enabled"):
        if _pathop is None or 'jseg0' not in _pathop:""",
"""    _pathop_n = None
    if _lk_cont is not None and 'juv_real_n' in _lk_cont:   # patch_natk: path kernels of the native pieces
        if _pathop is None or _PCPK.get("enabled") or HABITAT_SHRINK or TREND_ROUTING or K_DISC:
            raise NotImplementedError("patch_natk needs zdisp_mode pathkernel, no pcpk / habitat shrink / trend routing / k_discrepancy")
        _pathop_n = _lk_pathop(data, dict(juv_real=_lk_cont['juv_real_n'], ad_pieces_real=_lk_cont['ad_pieces_real_n']), '_n')
    _pcpk_in = None   # patch_pcpk1125
    if _PCPK.get("enabled"):
        if _pathop is None or 'jseg0' not in _pathop:""")

# project_and_scatter as a function of the path operator (called twice under natk)
sub(AP, """    _fo = project_and_scatter_age_structured(
        time, Ny, Nx, land_rows, land_cols,""",
"""    def _pas(_po):
      return project_and_scatter_age_structured(
        time, Ny, Nx, land_rows, land_cols,""")
sub(AP, """        path_op=_pathop,
        compounding_pk=_pcpk_in,
    )
    Sa_flat, Sj_flat, Fmax_flat, K_flat, Q_flat, Kbase_flat = _fo[:6]""",
"""        path_op=_po,
        compounding_pk=_pcpk_in,
      )
    _fo = _pas(_pathop)
    Q_flat_n = Qa_flat_n = None
    if _pathop_n is not None:   # patch_natk: journey survival of the native pieces (fields identical, only Q / Qa used)
        _fo_n = _pas(_pathop_n)
        Q_flat_n, Qa_flat_n = _fo_n[4], _fo_n[6]
    Sa_flat, Sj_flat, Fmax_flat, K_flat, Q_flat, Kbase_flat = _fo[:6]""")

sub(AP, """        Q_flat = Q_flat.at[..., 0].set(Sj_flat)
        Qa_flat = Qa_flat.at[..., 0].set(Sa_flat)
    numpyro.deterministic("Q_flat", Q_flat)""",
"""        Q_flat = Q_flat.at[..., 0].set(Sj_flat)
        Qa_flat = Qa_flat.at[..., 0].set(Sa_flat)
        if Q_flat_n is not None:
            Q_flat_n = Q_flat_n.at[..., 0].set(Sj_flat)
            Qa_flat_n = Qa_flat_n.at[..., 0].set(Sa_flat)
    numpyro.deterministic("Q_flat", Q_flat)
    if Q_flat_n is not None:   # patch_natk: read by natal_lik and the BBL chain
        numpyro.deterministic("Q_flat_n", Q_flat_n)
        numpyro.deterministic("Qa_flat_n", Qa_flat_n)""")

# native leaving -> native departure through the NATIVE own-cell share
sub(AP, """                _d = numpyro.deterministic(f"native_depart_{_ak}", jnp.clip(_L / jnp.maximum(1.0 - _own, 1e-6), 1e-6, 1.0 - 1e-6))""",
"""                _d = numpyro.deterministic(f"native_depart_{_ak}", jnp.clip(_L / jnp.maximum(1.0 - _lk_cont.get(f'own_{_ak}_n', _own), 1e-6), 1e-6, 1.0 - 1e-6))""")

# forward input + spin-up override
sub(AP, """    colon_clock_in = None
    urban_mating_in = None""",
"""    natk_in = None
    if Q_flat_n is not None:   # patch_natk: (iota grid, native juvenile stack, edges, adult kernel, edge, Q, Qa)
        natk_in = (jnp.asarray(native_departure_weight_grid(data['initpop_latent'])), _kern['juv_n'], _kern['juve_n'],
                   _kern['ad_n'], _kern['ade_n'], Q_flat_n, Qa_flat_n)
    colon_clock_in = None
    urban_mating_in = None""")
sub(AP, """        **({} if _res_in is None else {'adult_resident': _res_in}),""",
"""        **({} if _res_in is None else {'adult_resident': _res_in}),
        **({} if natk_in is None else {'native_kernels': _o.get('natk', natk_in)}),""")
sub(AP, """        if gk_in is not None:   # growth_kernel: the learned coefficient fields at the first habitat years' mean
            _ov['gk']""",
"""        if natk_in is not None:   # patch_natk: native journey survival tiled like Q / Qa
            _ov['natk'] = natk_in[:5] + (_tile(natk_in[5]), _tile(natk_in[6]))
        if gk_in is not None:   # growth_kernel: the learned coefficient fields at the first habitat years' mean
            _ov['gk']""")

# ---------------- age_forward ----------------
sub(AF, """    adult_journey=None,
    juvenile_departure_z=None,
    return_pieces=False,
):""", """    adult_journey=None,
    juvenile_departure_z=None,
    return_pieces=False,
    origin_scale=None,
):""")
sub(AF, """        _pieces_fft, _Qa_g, _Sa_g = adult_journey
        adult_boosted = adult_dispersers / (adult_edge_correction + eps)""",
"""        _pieces_fft, _Qa_g, _Sa_g = adult_journey
        adult_boosted = (adult_dispersers if origin_scale is None else adult_dispersers * origin_scale) / (adult_edge_correction + eps)""")
sub(AF, """                    juvenile_dispersal_vectorized(N_j * p_total, juvenile_fft_kernel_stack, Q_grid, juvenile_edge_correction_stack,""",
"""                    juvenile_dispersal_vectorized(N_j * p_total if origin_scale is None else N_j * p_total * origin_scale,
                                                  juvenile_fft_kernel_stack, Q_grid, juvenile_edge_correction_stack,""")
sub(AF, """    adult_resident=None,
):
    \"\"\"Run the age-structured simulation""", """    adult_resident=None,
    native_kernels=None,
):
    \"\"\"Run the age-structured simulation""")
sub(AF, """        adj_pieces_fft = adult_journey_pieces_fft(juvenile_fft_kernel_stack, adult_fft_kernel)          # (K, Ly, Lx)
    def scatter_t(""",
"""        adj_pieces_fft = adult_journey_pieces_fft(juvenile_fft_kernel_stack, adult_fft_kernel)          # (K, Ly, Lx)
    if native_kernels is not None:   # patch_natk: origin-weighted native kernel set
        if adult_journey_Q is None or not SETTLE_PERPIECE or SETTLE_PP_AGES != 'both':
            raise NotImplementedError('patch_natk: per-piece settlement (both ages) with the adult journey only')
        _nk_iota, _nk_juv, _nk_juve, _nk_ad, _nk_ade, _nk_Q, _nk_Qa = native_kernels
        _nk_iota = jnp.asarray(_nk_iota, zero_grid.dtype)
        adj_pieces_fft_n = adult_journey_pieces_fft(_nk_juv, _nk_ad)
    def scatter_t(""")
sub(AF, """                juvenile_departure_z=(None if Z_COLAGE_LAND is None else zero_grid.at[land_rows, land_cols].set(Z_COLAGE_LAND[t])),
                return_pieces=True)
            _Qa_g = zero_Q_grid.at[:, land_rows, land_cols].set(adult_journey_Q[t].T)""",
"""                juvenile_departure_z=(None if Z_COLAGE_LAND is None else zero_grid.at[land_rows, land_cols].set(Z_COLAGE_LAND[t])),
                return_pieces=True, origin_scale=(None if native_kernels is None else 1.0 - _nk_iota))
            if native_kernels is not None:   # patch_natk: the native share of each origin's movers, native kernels
                _, _apcs_n, _, _jpcs_n = dispersal_step_age_structured(
                    N_a, N_j, K_g, dispersal_logit_intercept + dispersal_random[t], dispersal_logit_slope, target_fraction,
                    _nk_ade, _nk_juve, _nk_ad, _nk_juv,
                    Q_grid=Q_g, eps=1e-6, adult_logit_offset=dispersal_adult_offset, crowding_beta=crowding_beta,
                    crowding_kappa=crowding_kappa,
                    kernel_weights=(juvenile_kernel_weights if juvenile_kernel_weights is None
                                    or juvenile_kernel_weights.ndim == 1 else juvenile_kernel_weights[t]),
                    veit_departure=veit_departure,
                    departure_scale=(dep_scale_g if adult_resident is None else _res_dep_scale(dep_scale_g, N_a, R_res)),
                    attraction=attr_static, habk=habk_static, origin_weights=None, juvenile_alt=None, adult_region=None,
                    juvenile_departure_mult=juvenile_departure_mult, allee_gamma_dep=allee_gamma, allee_relative_dep=allee_relative,
                    adult_journey=(adj_pieces_fft_n, zero_Q_grid.at[:, land_rows, land_cols].set(_nk_Qa[t].T), Sa_g),
                    juvenile_departure_z=(None if Z_COLAGE_LAND is None else zero_grid.at[land_rows, land_cols].set(Z_COLAGE_LAND[t])),
                    return_pieces=True, origin_scale=_nk_iota)
            _Qa_g = zero_Q_grid.at[:, land_rows, land_cols].set(adult_journey_Q[t].T)""")
sub(AF, """            juvenile_stayers = _jst
            N_a_post = _ast + adult_arriving""",
"""            if native_kernels is not None:   # patch_natk: native pieces settle and survive with their own Q / Qa
                if sort_in is not None or regk_ow is not None or directional_weights is not None or kernel_ramp is not None:
                    raise NotImplementedError('patch_natk: not combined with sorting / region kernels / directional choice / ramp')
                if SETTLE_PP_MASK:
                    _jpcs_n, _apcs_n = _jpcs_n * land_mask[None], _apcs_n * land_mask[None]
                if _doset:
                    _jpcs_n = window_settle_pieces((_jpcs_n,), K_g, SETTLE_WINDOW_R)[0]
                    _apcs_n = window_settle_pieces((_apcs_n,), K_g, SETTLE_WINDOW_R)[0]
                juvenile_arriving = juvenile_arriving + jnp.sum(_jpcs_n * zero_Q_grid.at[:, land_rows, land_cols].set(_nk_Q[t].T), axis=0)
                adult_arriving = adult_arriving + jnp.sum(_apcs_n * zero_Q_grid.at[:, land_rows, land_cols].set(_nk_Qa[t].T), axis=0) / jnp.maximum(Sa_g, 1e-6)
            juvenile_stayers = _jst
            N_a_post = _ast + adult_arriving""")

# ---------------- natal_lik ----------------
# intermediate moves: native pieces for the iota share
sub(NL, "def _imv_setup(trace, g, cache, T, Ntot_ad, K, Sa, scale, dc, sdest, Qa_land=None, bs_ctx=None):",
        "def _imv_setup(trace, g, cache, T, Ntot_ad, K, Sa, scale, dc, sdest, Qa_land=None, bs_ctx=None, Qa_land_n=None):")
sub(NL, """    if journey:
        Pf = rf(remap(memb * Wr[None]))                                               # (K, L2y, L2x // 2 + 1)""",
"""    natk = Qa_land_n is not None   # patch_natk
    if natk:
        if not journey or 'lk_ad_real_n' not in trace:
            raise NotImplementedError('patch_natk: intermediate moves need the adult journey and learned native kernels')
        from src.model import age_forward as _af3
        _iot = cache['w_nat']                                                         # (NL,)
        edge_n = g('lk_ad_edge_n')[0][rows, cols]
        Pf_n = rf(remap(_af3.adult_journey_membership(jnp.fft.fft2(g('lk_juv_real_n'))) * g('lk_ad_real_n')[0][None]))
    if journey:
        Pf = rf(remap(memb * Wr[None]))                                               # (K, L2y, L2x // 2 + 1)""")
sub(NL, """        if journey:
            F = rf(grid(disp / (edge + 1e-6)))
            mk = irf(F[:, None] * Pf[None])[:, :, rows, cols]                          # (n, K, NL)
            mv = jnp.einsum('nke,nek->ne', mk, Qa[ty])""",
"""        if journey and natk:   # patch_natk: origin share (1 - iota) introduced, iota native; each with its own Qa
            if bs_ctx is not None and not band_pp_on('imv'):
                raise NotImplementedError('patch_natk: intermediate moves with whole-arrival bandsettle')
            if bs_ctx is not None and not sdest:
                raise NotImplementedError('bandsettle: intermediate_moves with sdest off')
            _pp = bs_ctx is not None
            # each kernel set in its own checkpoint: the backward pass rematerialises one set's (n, K, L2y, L2x) pieces at
            # a time (memory: the two sets together did not fit an A100), values unchanged
            def _set_mv(d_s, e_s, P_s, Q_s, ty_):   # pieces one at a time (lax.map + checkpoint): memory ~ 1/K of the stack
                F_ = rf(grid(d_s / (e_s + 1e-6)))                                       # (n, L2y, L2x // 2 + 1)
                @jax.checkpoint
                def _one(args):
                    P_k, Q_k = args                                                    # (L2y, L2x // 2 + 1), (n, NL)
                    mk_ = irf(F_ * P_k[None])[:, rows, cols]                           # (n, NL)
                    if _pp:
                        mk_ = band_settle_pieces(mk_[:, None], bs_ctx, ty_)[:, 0]
                    return mk_ * Q_k
                return jnp.sum(jax.lax.map(_one, (P_s, jnp.moveaxis(Q_s, -1, 0))), axis=0)
            mv = _set_mv(disp * (1.0 - _iot), edge, Pf, Qa[ty], ty) + _set_mv(disp * _iot, edge_n, Pf_n, Qa_land_n[ty], ty)
            if _pp:
                return stay * Sat + mv
            return stay * Sat + mv if sdest else stay + mv / jnp.maximum(Sat, 1e-30)
        if journey:
            F = rf(grid(disp / (edge + 1e-6)))
            mk = irf(F[:, None] * Pf[None])[:, :, rows, cols]                          # (n, K, NL)
            mv = jnp.einsum('nke,nek->ne', mk, Qa[ty])""")
sub(NL, """                                        land('Qa_flat') if 'Qa_flat' in trace else None,
                                        bs_ctx=(_bs if band_settle_on('imv') else None))""",
"""                                        land('Qa_flat') if 'Qa_flat' in trace else None,
                                        bs_ctx=(_bs if band_settle_on('imv') else None),
                                        Qa_land_n=(land('Qa_flat_n') if 'Qa_flat_n' in trace else None))""")
# juveniles: native rows for the iota(c) share
sub(NL, """    move = jnp.einsum('nek,nek->ne', W, Q[t])                                               # (n, NL)""",
"""    _natk = 'Q_flat_n' in trace   # patch_natk
    if _natk:
        if 'lk_juv_real_n' not in trace or share is not None or 'sort_s' in trace or S['mW'] is not None or 'settle_mort_m' in trace:
            raise NotImplementedError('patch_natk: natal juveniles with learned kernels only (no share / sorting / regk / settle_mort)')
        _Pn = g('lk_juv_real_n'); _En = g('lk_juv_edge_n')
        W_n = (jnp.moveaxis(_Pn[:, S['dy'], S['dx']], 0, -1) / (jnp.moveaxis(_En[:, S['rc'], S['cc']], 0, -1)[:, None, :] + 1e-6)).astype(Q.dtype)
        Q_n = land('Q_flat_n'); _ioc = cache['w_nat'][c].astype(Q.dtype)
        W = W * (1.0 - _ioc)[:, None, None]; W_n = W_n * _ioc[:, None, None]   # the origin's split (sums to the mixture)
    move = jnp.einsum('nek,nek->ne', W, Q[t])                                               # (n, NL)
    if _natk:
        move = move + jnp.einsum('nek,nek->ne', W_n, Q_n[t])""")
sub(NL, """        _mvj = jnp.einsum('nke,nek->ne', band_settle_pieces(p[:, None, None] * jnp.moveaxis(W, -1, 1), _bs, t), Q[t])
    elif band_settle_on('juv'):""",
"""        _mvj = jnp.einsum('nke,nek->ne', band_settle_pieces(p[:, None, None] * jnp.moveaxis(W, -1, 1), _bs, t), Q[t])
        if _natk:
            _mvj = _mvj + jnp.einsum('nke,nek->ne', band_settle_pieces(p[:, None, None] * jnp.moveaxis(W_n, -1, 1), _bs, t), Q_n[t])
    elif _natk and band_settle_on('juv'):
        raise NotImplementedError('patch_natk: natal juveniles with whole-arrival bandsettle')
    elif band_settle_on('juv'):""")
# adults (first observed step)
sub(NL, """            Qa = land('Qa_flat')                                                                 # (T, NL, K)
            move_a = jnp.einsum('nek,nek->ne', Wa_[:, :, None] * Ma_, Qa[ta])                   # (n, NL)
            if band_pp_on('ad'):   # refitfix merge: option b -- settle each piece, Qa_k at the settled cell, no Sa ratio
                if not sdest:
                    raise NotImplementedError('bandsettle: adult records with sdest off')
                move_a = jnp.einsum('nke,nek->ne', band_settle_pieces(jnp.moveaxis(Wa_[:, :, None] * Ma_, -1, 1), _bs, ta), Qa[ta])""",
"""            Qa = land('Qa_flat')                                                                 # (T, NL, K)
            _natka = 'Qa_flat_n' in trace   # patch_natk: native pieces for the iota(origin) share
            if _natka:
                if 'lk_ad_real_n' not in trace or A['mW'] is not None:
                    raise NotImplementedError('patch_natk: adult records with learned kernels only')
                _ioa = cache['w_nat'][ca].astype(Q.dtype)
                _Kn = g('lk_ad_real_n'); _En2 = g('lk_ad_edge_n')
                Wa_n = (_Kn[0][A['dy'], A['dx']] / (_En2[0][A['rc'], A['cc']][:, None] + 1e-6)).astype(Q.dtype) * _ioa[:, None]
                Ma_n = jnp.moveaxis(_af.adult_journey_membership(jnp.fft.fft2(g('lk_juv_real_n')))[:, A['dy'], A['dx']], 0, -1).astype(Q.dtype)
                Wa_ = Wa_ * (1.0 - _ioa)[:, None]
                Qa_n = land('Qa_flat_n')
            move_a = jnp.einsum('nek,nek->ne', Wa_[:, :, None] * Ma_, Qa[ta])                   # (n, NL)
            if _natka:
                move_a = move_a + jnp.einsum('nek,nek->ne', Wa_n[:, :, None] * Ma_n, Qa_n[ta])
            if band_pp_on('ad'):   # refitfix merge: option b -- settle each piece, Qa_k at the settled cell, no Sa ratio
                if not sdest:
                    raise NotImplementedError('bandsettle: adult records with sdest off')
                move_a = jnp.einsum('nke,nek->ne', band_settle_pieces(jnp.moveaxis(Wa_[:, :, None] * Ma_, -1, 1), _bs, ta), Qa[ta])
                if _natka:
                    move_a = move_a + jnp.einsum('nke,nek->ne', band_settle_pieces(jnp.moveaxis(Wa_n[:, :, None] * Ma_n, -1, 1), _bs, ta), Qa_n[ta])
            elif _natka and band_settle_on('ad'):
                raise NotImplementedError('patch_natk: adult records with whole-arrival bandsettle')""")

# ---------------- laplace_fit_diag: BBL backward chain ----------------
sub(LF, """    if dict(getattr(ap, '_LK', {}) or {}).get('family') == 'continental':   # learnk: start at the base kernels (q at the base mean)""",
"""    if getattr(ap, 'NATK', False):   # patch_natk: native deviations start at 0 (native kernels = introduced), not a prior draw
        for _k in ('natk_dlog_common', 'natk_dlog_juv', 'natk_dlog_ad'):
            if _k not in lat_init_keys:
                lat[_k] = jnp.asarray(0.0)
    if dict(getattr(ap, '_LK', {}) or {}).get('family') == 'continental':   # learnk: start at the base kernels (q at the base mean)""")
p = f"{D}/{LF}"; t = open(p, encoding='utf-8').read()
i0 =t.index("    def _bbl_move_fields(trace, Sa, beta_m):")
a = t.index("        if 'Qa_flat' in trace:\n", i0)
b = t.index("        _G0 = G\n", a)
blk = t[a:b]
blk = (blk.replace("if 'Qa_flat' in trace:", "if _QK in trace:").replace("trace['Qa_flat']", "trace[_QK]")
          .replace("'lk_juv_real' in trace", "_JK in trace").replace("trace['lk_juv_real']", "trace[_JK]"))
blk = ''.join(('    ' + ln if ln.strip() else ln) for ln in blk.splitlines(True))
new = ("        def _gm_build(_QK, kf, _JK):   # patch_natk: the first-step piece fields for one kernel set\n"
       "            Gm = None\n" + blk + "            return Gm\n"
       "        Gm = _gm_build('Qa_flat', kf, 'lk_juv_real')\n"
       "        _natk = 'Qa_flat_n' in trace\n"
       "        Gm_n = None\n"
       "        if _natk:   # patch_natk: native set for the iota(origin) share of each move\n"
       "            kf_n = jnp.fft.fft2(trace['lk_ad_real_n']['value'][0]); edge_nl = jnp.asarray(trace['lk_ad_edge_n']['value'][0])[R_, C_]\n"
       "            _iot = jnp.asarray(ap.native_departure_weight_grid(sb.data['initpop_latent'])[R_, C_])\n"
       "            Gm_n = _gm_build('Qa_flat_n', kf_n, 'lk_juv_real_n')\n")
t = t[:a] + new + t[b:]
old_loop = """            if j == 1 and Gm is not None:
                mv = sum(corr(Gm[1][:, k], Gm[0][k]) for k in range(Gm[0].shape[0]))
                G = (1. - p) * G + p * mv / (edge_l + 1e-6)
            elif _bso:   # bandsettle: movers settle after landing -> value at landing y = S^T G (weights K_t, year t)
                _GT = _NLbs.band_settle_T(G, _bsc[0][t][:, None, :], _bsc[1][t][:, None, :], _bsc)
                G = (1. - p) * G + p * corr(_GT) / (edge_l + 1e-6)
            else:
                G = (1. - p) * G + p * corr(G) / (edge_l + 1e-6)"""
new_loop = """            if j == 1 and Gm is not None:
                mv = sum(corr(Gm[1][:, k], Gm[0][k]) for k in range(Gm[0].shape[0]))
                if _natk:   # patch_natk: origin share (1 - iota) introduced, iota native
                    G = (1. - p) * G + p * ((1. - _iot) * mv / (edge_l + 1e-6)
                                            + _iot * sum(corr(Gm_n[1][:, k], Gm_n[0][k]) for k in range(Gm_n[0].shape[0])) / (edge_nl + 1e-6))
                else:
                    G = (1. - p) * G + p * mv / (edge_l + 1e-6)
            elif _bso:   # bandsettle: movers settle after landing -> value at landing y = S^T G (weights K_t, year t)
                _GT = _NLbs.band_settle_T(G, _bsc[0][t][:, None, :], _bsc[1][t][:, None, :], _bsc)
                if _natk:
                    G = (1. - p) * G + p * ((1. - _iot) * corr(_GT) / (edge_l + 1e-6) + _iot * corr(_GT, kf_n) / (edge_nl + 1e-6))
                else:
                    G = (1. - p) * G + p * corr(_GT) / (edge_l + 1e-6)
            else:
                if _natk:
                    G = (1. - p) * G + p * ((1. - _iot) * corr(G) / (edge_l + 1e-6) + _iot * corr(G, kf_n) / (edge_nl + 1e-6))
                else:
                    G = (1. - p) * G + p * corr(G) / (edge_l + 1e-6)"""
assert t.count(old_loop) == 1
t = t.replace(old_loop, new_loop)
open(p, 'w', encoding='utf-8').write(t)
print('patch_natk applied to', D)
