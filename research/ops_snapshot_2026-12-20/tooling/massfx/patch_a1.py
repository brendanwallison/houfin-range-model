"""A1 exact (12-08): the four cell-leaving priors act on REALIZED leaving after settlement, not on landing.
Switch HOUFIN_LEAVE_REAL=1 (default off = CAND2 exactly). Design (editor 12-08, option i):
  realized leaving = X * r,  X = the quantity each inverse-gamma prior acts on now (juveniles: landing leaving L; adults with
  POP_LEAVE_PRIOR: the population value (1 - psi) L_mobile), r = breeder-weighted (1 - settled own-cell share) /
  (1 - unsettled own-cell share) of a unit of departers, from the forward's own per-piece kernels, land edges and capacity-window
  settlement (pp_self_weights, the closed form the contribution audit checks numerically), journey survival 1 (as the current prior).
  Native rates: native kernels over native-core cells (iota = 1); outside rates: introduced kernels over cells with iota = 0;
  weights = year-end breeders 2010-2025 (sources: established populations, ledger 494/687). Stop-gradient on the weights and on
  the capacity field K (the prior is about movement, not where birds live); the gradient flows through the kernels.
  Factor: log IG(r X; a, b) - log IG(X; a, b) per rate (no Jacobian, as the POP_LEAVE factor). Settlement off -> r = 1 exactly.
usage: python patch_a1.py <code_root>"""
import sys
from pathlib import Path
R = Path(sys.argv[1])


def rep(s, old, new, n=1):
    k = s.count(old); assert k == n, (old[:90], k); return s.replace(old, new)


p = R / 'src/model/age_priors.py'; s = p.read_text()
if 'LEAVE_REAL' not in s:
    s = rep(s, "POP_LEAVE_PRIOR = _os_sk.environ.get('HOUFIN_POP_LEAVE_",
            "LEAVE_REAL = _os_sk.environ.get('HOUFIN_LEAVE_REAL', '0') == '1'   # A1 exact (12-08): leaving priors on realized leaving after settlement\n"
            "_A1X = {}\n"
            "POP_LEAVE_PRIOR = _os_sk.environ.get('HOUFIN_POP_LEAVE_")
    # record X and (a, b) at each of the four prior sites
    s = rep(s, """                _Lo = numpyro.sample(f"else_leave_{_ak}", dist.InverseGamma(_ea, _eb))
""", """                _Lo = numpyro.sample(f"else_leave_{_ak}", dist.InverseGamma(_ea, _eb))
                _A1X[('out', _ak)] = (_Lo, _ea, _eb)
""")
    s = rep(s, """                    numpyro.factor('else_leave_pop_ad_prior', dist.InverseGamma(_ea, _eb).log_prob(jnp.maximum(_Lp, 1e-9))
                                   - dist.InverseGamma(_ea, _eb).log_prob(_Lo))
""", """                    numpyro.factor('else_leave_pop_ad_prior', dist.InverseGamma(_ea, _eb).log_prob(jnp.maximum(_Lp, 1e-9))
                                   - dist.InverseGamma(_ea, _eb).log_prob(_Lo))
                    _A1X[('out', _ak)] = (_Lp, _ea, _eb)
""")
    s = rep(s, """                _L = numpyro.sample(f"native_leave_{_ak}", dist.InverseGamma(_al, _be))
""", """                _L = numpyro.sample(f"native_leave_{_ak}", dist.InverseGamma(_al, _be))
                _A1X[('nat', _ak)] = (_L, _al, _be)
""")
    s = rep(s, """                    numpyro.factor('native_leave_pop_ad_prior', dist.InverseGamma(_al, _be).log_prob(jnp.maximum(_Lp, 1e-9))
                                   - dist.InverseGamma(_al, _be).log_prob(_L))
""", """                    numpyro.factor('native_leave_pop_ad_prior', dist.InverseGamma(_al, _be).log_prob(jnp.maximum(_Lp, 1e-9))
                                   - dist.InverseGamma(_al, _be).log_prob(_L))
                    _A1X[('nat', _ak)] = (_Lp, _al, _be)
""")
    # the realized-leaving factor, right after the main forward
    s = rep(s, """    _sim = _run_forward(process_noise, _F_sim, _nest_arg=True)
    densities, Na_grid, Nj_grid = _sim[:3]
""", """    _sim = _run_forward(process_noise, _F_sim, _nest_arg=True)
    densities, Na_grid, Nj_grid = _sim[:3]
    if LEAVE_REAL:   # A1 exact (12-08), see patch_a1.py
        if natk_in is None or len(_A1X) != 4:
            raise NotImplementedError('HOUFIN_LEAVE_REAL needs the native kernels and all four leaving priors (native_leave, else_param leave)')
        from src.model import age_forward as _afl
        _land = jnp.asarray(data['land_mask']).astype(jnp.float64); _rw = int(_afl.SETTLE_WINDOW_R)
        _doset = bool(int(SETTLE_BLOCK or 0)) and _rw > 0 and not _afl.SETTLE_FORCE_OFF   # same rule as the forward (age_forward l.1051)
        _yrs = np.asarray(data['years']); _sel = np.flatnonzero((_yrs >= 2010) & (_yrs <= 2025))
        _Kt = jax.lax.stop_gradient(jnp.zeros((len(_sel),) + _land.shape).at[:, land_rows, land_cols].set(K_flat[_sel]))
        _Wt = jax.lax.stop_gradient(Na_grid[_sel])
        _io = jnp.asarray(native_departure_weight_grid(data['initpop_latent']))
        _sets = {'nat': (_io >= 1. - 1e-9) * _land, 'out': (_io <= 1e-9) * _land}

        def _krl(kf):
            return jnp.fft.ifft2(jnp.asarray(kf).astype(jnp.complex128), axes=(-2, -1)).real

        def _shiftg(G, dy, dx):
            H, W = G.shape[-2:]
            pp = jnp.pad(G, [(0, 0)] * (G.ndim - 2) + [(_rw, _rw), (_rw, _rw)])
            return pp[..., _rw + dy:_rw + dy + H, _rw + dx:_rw + dx + W]

        def _own(kr, edge, Kg, settle, w=None, eps=1e-6):   # = contribution_budget_pnk.pp_self_weights with Qk = 1
            Ly, Lx = kr.shape[-2:]
            if settle:
                S = _afl._box_sum(Kg, _rw); ok = S > 1e-12
                g = jnp.where(ok, _land / jnp.where(ok, S, 1.), 0.)
                acc = 0.
                for dy in range(-_rw, _rw + 1):
                    for dx in range(-_rw, _rw + 1):
                        acc = acc + kr[:, dy % Ly, dx % Lx][:, None, None] * _shiftg(g, dy, dx)[None]
                sw = Kg[None] * acc + kr[:, 0, 0][:, None, None] * (_land * (1. - ok))[None]
            else:
                sw = kr[:, 0, 0][:, None, None] * _land[None]
            if w is not None:
                sw = sw * jnp.asarray(w).reshape((-1, 1, 1))
            e = edge if edge.ndim == 3 else edge[None]
            return jnp.sum(sw / (e + eps), axis=0)

        _jw = juv_w if (juv_w is None or jnp.ndim(juv_w) == 1) else None
        if juv_w is not None and jnp.ndim(juv_w) > 1:
            raise NotImplementedError('HOUFIN_LEAVE_REAL: time-varying juvenile kernel weights')
        _KK = {'out': dict(juv=(_krl(_kern['juv']), _kern['juve'], _jw),
                           ad=(_krl(_afl.adult_journey_pieces_fft(_kern['juv'], _kern['ad'])), _kern['ade'], None)),
               'nat': dict(juv=(_krl(_kern['juv_n']), _kern['juve_n'], _jw),
                           ad=(_krl(_afl.adult_journey_pieces_fft(_kern['juv_n'], _kern['ad_n'])), _kern['ade_n'], None))}
        _a1 = []
        for (_rg, _ak), (_X, _ia, _ib) in sorted(_A1X.items()):
            _kr_, _ed, _ww = _KK[_rg][_ak]
            _ou = _own(_kr_, _ed, None, False, _ww)
            _num = 0.; _den = 0.
            for _i in range(len(_sel)):
                _os_ = _own(_kr_, _ed, _Kt[_i], _doset, _ww) if _doset else _ou
                _wi = _Wt[_i] * _sets[_rg]
                _num = _num + jnp.sum(_wi * (1. - _os_)); _den = _den + jnp.sum(_wi * (1. - _ou))
            _r = numpyro.deterministic(f'leave_real_ratio_{_rg}_{_ak}', _num / jnp.maximum(_den, 1e-300))
            _Xr = numpyro.deterministic(f'leave_real_{_rg}_{_ak}', _r * _X)
            _a1.append(dist.InverseGamma(_ia, _ib).log_prob(jnp.maximum(_Xr, 1e-9)) - dist.InverseGamma(_ia, _ib).log_prob(jnp.maximum(_X, 1e-9)))
        numpyro.factor('leave_real_prior', jnp.sum(jnp.stack(_a1)))
""")
    p.write_text(s)
print('A1 patched', R)

# reset the per-call record at the top of build_model_2d (the priors run once per model call)
s = p.read_text()
if '_A1X.clear()' not in s:
    s = rep(s, '''def build_model_2d(data, prior_scale=1.0):
    """The NumPyro model: priors -> demographic fields -> forward sim -> NB2 likelihood.
''', '''def build_model_2d(data, prior_scale=1.0):
    """The NumPyro model: priors -> demographic fields -> forward sim -> NB2 likelihood.
''')
    i = s.index('def build_model_2d(data, prior_scale=1.0):'); j = s.index('"""', s.index('"""', i) + 3) + 3
    s = s[:j] + '\n    _A1X.clear()   # A1 (12-08): fresh record of the four leaving-prior quantities each model call' + s[j:]
    p.write_text(s)
print('A1 reset inserted')
