"""A7 (12-08): presence curve size tied to the fitted BBS NB2 size. Switch HOUFIN_PRES_K_BBS=1 (default off = CAND2 exactly).
Every NB2 'a bird is there' probability g(N) = 1 - (1 + N/k)^(-k) in the fit (museum specimens, range absences, early-CBC
presences, range presences) uses k = phi(N) = concentration * smooth_mu_floor(N)^kappa: the BBS route-count size of eq. 17/S34
at the same route-count-scale mean N (tier 0, the standard-quality BBS tier), instead of the constant presence_k .437.
usage: python patch_a7.py <code_root>"""
import sys
from pathlib import Path
R = Path(sys.argv[1])


def rep(s, old, new, n=1):
    k = s.count(old); assert k == n, (old[:90], k); return s.replace(old, new)


# ---- specimen_lik.py: k may be a callable of the decade-mean cell total
p = R / 'research/exp/invasion_sandbox/specimen_lik.py'; s = p.read_text()
if 'PRES_K_BBS' not in s:
    s = rep(s, """    Ncd = jnp.sum(cache['tmask'] * N_land[:, cache['cell']].T, axis=1)          # decade-mean cell total per row
    ls = jnp.asarray(log_s)""", """    Ncd = jnp.sum(cache['tmask'] * N_land[:, cache['cell']].T, axis=1)          # decade-mean cell total per row
    if callable(k):   # PRES_K_BBS (A7, 12-08): size as a function of the row's mean
        k = k(Ncd)
    ls = jnp.asarray(log_s)""")
    s = rep(s, """    Ncd = jnp.sum(cache['tmask'] * N_land[:, cache['cell']].T, axis=1)
    ls = jnp.asarray(log_s)""", """    Ncd = jnp.sum(cache['tmask'] * N_land[:, cache['cell']].T, axis=1)
    if callable(k):   # PRES_K_BBS (A7, 12-08)
        k = k(Ncd)
    ls = jnp.asarray(log_s)""")
    p.write_text(s)

# ---- laplace_fit_diag.py
p = R / 'research/exp/invasion_sandbox/laplace_fit_diag.py'; s = p.read_text()
if 'PRES_K_BBS' not in s:
    s = rep(s, """        pcost = 0.
        if pres is not None:
            Nl = (trace['Na_grid']['value'] + trace['Nj_grid']['value'])[:, pres['rows'], pres['cols']] * pres['scale']
            A = jnp.sum(Nl[pres['t'][:, None], pres['src']] * pres['w'], axis=1)
            kk = a.presence_k
            pcost""", """        # PRES_K_BBS (A7, 12-08; switch HOUFIN_PRES_K_BBS=1): presence size = the fitted BBS NB2 size at the same mean,
        # phi(N) = concentration x smooth_mu_floor(N)^kappa (eq. 17 / S34, tier 0); off = the constant presence_k
        _pkb = os.environ.get('HOUFIN_PRES_K_BBS', '0') == '1'
        if _pkb:
            _c0 = trace['concentration']['value']; _kp = trace['obs_conc_kappa']['value'] if kappa_on else 0.
            kfun = (lambda N_: _c0 * jnp.power(ap.smooth_mu_floor(jnp.maximum(N_, 0.)), _kp)) if kappa_on else (lambda N_: _c0 * jnp.ones_like(N_))
        else:
            kfun = None
        pcost = 0.
        if pres is not None:
            Nl = (trace['Na_grid']['value'] + trace['Nj_grid']['value'])[:, pres['rows'], pres['cols']] * pres['scale']
            A = jnp.sum(Nl[pres['t'][:, None], pres['src']] * pres['w'], axis=1)
            kk = kfun(A) if _pkb else a.presence_k
            pcost""")
    s = rep(s, """            acost = jnp.sum(absn['w'] * a.presence_k * jnp.log1p(jnp.maximum(Na, 0.) / a.presence_k))""",
            """            _ka = kfun(Na) if _pkb else a.presence_k
            acost = jnp.sum(absn['w'] * _ka * jnp.log1p(jnp.maximum(Na, 0.) / _ka))""")
    s = rep(s, """            kk = a.range_presence_k or a.presence_k
            _pdet""", """            kk = kfun(jnp.maximum(Np, 0.)) if _pkb else (a.range_presence_k or a.presence_k)
            _pdet""")
    s = rep(s, """                snll = spc['SL'].specimen_nll_counts(_Ns, spc, xsp[:2], _bt, xsp[3])""",
            """                snll = spc['SL'].specimen_nll_counts(_Ns, spc, xsp[:2], _bt, xsp[3], **({'k': kfun} if _pkb else {}))""")
    s = rep(s, """                snll = spc['SL'].specimen_nll(_Ns, spc, xsp[:2], _bt)""",
            """                snll = spc['SL'].specimen_nll(_Ns, spc, xsp[:2], _bt, **({'k': kfun} if _pkb else {}))""")
    p.write_text(s)
print('A7 patched', R)
