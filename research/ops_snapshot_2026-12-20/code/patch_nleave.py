"""code_nleave (2026-11-20, user-approved): native-core cell-LEAVING priors with nu derived, age-specific.
population_model.native_leave {"enabled": true, "juv": [alpha, beta], "ad": [alpha, beta], "init": [L_juv0, L_ad0]}:
  L_age ~ InverseGamma(alpha, beta) = share of native-core (w = 1) birds of that age that leave their 54-km cell in a year;
  native departure d = L / (1 - k0_age) (k0 = own-cell share of the learned unit-mass master kernel), clipped to (1e-6, 1-1e-6);
  nu_age = 1 - d / p_cont_age (p_cont = the continental departure form at x = 1); departure scale_age = 1 - nu_age * w_nat.
  Replaces the single native_departure_r site; requires native_departure.enabled, departure_form and continental learned kernels.
Consumers patched: age_priors (sites), age_forward (tuple scale -> juvenile / adult), natal_lik (juvenile / adult records),
laplace_fit_diag (BBL adult departure; init of the new sites)."""
R = '/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/code_nleave/'


def sub(path, old, new, n=1):
    p = R + path
    s = open(p, encoding='utf8').read()
    assert s.count(old) == n, (path, s.count(old), old[:80])
    open(p, 'w', encoding='utf8').write(s.replace(old, new))
    print('ok', path, old[:60].strip())


# ---- age_priors ----
ap = 'src/model/age_priors.py'
sub(ap, 'NATIVE_DEPARTURE = bool(_NATDEP.get("enabled", False))\n',
    'NATIVE_DEPARTURE = bool(_NATDEP.get("enabled", False))\n'
    '_NLV = dict(_POP_SPEC.get("native_leave") or {})   # code_nleave 11-20\n'
    'NATIVE_LEAVE = bool(_NLV.get("enabled", False))\n')
sub(ap, '    if NATIVE_DEPARTURE:\n        # native_departure.pinned (2026-11-08, user)',
        '    if NATIVE_DEPARTURE and not NATIVE_LEAVE:\n        # native_departure.pinned (2026-11-08, user)')
old_lvp = '        _LVP = dict(_POP_SPEC.get("leave_prior") or {})\n'
block = '''        if NATIVE_LEAVE:   # code_nleave 11-20: native-core cell-leaving priors; nu derived per age (see patch_nleave.py)
            if not NATIVE_DEPARTURE or _lk_cont is None or 'own_juv' not in _lk_cont:
                raise NotImplementedError("native_leave needs native_departure.enabled and the continental learned kernels")
            _one = jnp.ones(())
            _pc = (_afm.depf_p(_afm.DEPF_JUV, _one, s_j_in[0], s_j_in[1]), _afm.depf_p(_afm.DEPF_AD, _one, s_j_in[2], s_j_in[3]))
            _w = native_shape / jnp.maximum(jnp.max(native_shape), 1e-12)
            _sc = []
            for _ak, _p, _own in (('juv', _pc[0], _lk_cont['own_juv']), ('ad', _pc[1], _lk_cont['own_ad'])):
                _al, _be = [float(v) for v in _NLV[_ak]]
                _L = numpyro.sample(f"native_leave_{_ak}", dist.InverseGamma(_al, _be))
                _d = numpyro.deterministic(f"native_depart_{_ak}", jnp.clip(_L / jnp.maximum(1.0 - _own, 1e-6), 1e-6, 1.0 - 1e-6))
                _nu = numpyro.deterministic(f"native_nu_{_ak}", 1.0 - _d / jnp.maximum(_p, 1e-9))
                _sc.append(1.0 - _nu * _w)
            departure_scale = (_sc[0], _sc[1])
'''
sub(ap, old_lvp, block + old_lvp)
sub(ap, '        departure_scale = (departure_scale if departure_scale is not None else jnp.ones_like(native_shape)) * g_dep\n',
        '        if isinstance(departure_scale, tuple):\n            raise NotImplementedError("departure_global with native_leave")\n'
        '        departure_scale = (departure_scale if departure_scale is not None else jnp.ones_like(native_shape)) * g_dep\n')

# ---- age_forward ----
af = 'src/model/age_forward.py'
sub(af, '        p_total, p_adult = p_total * departure_scale, p_adult * departure_scale\n',
        '        if isinstance(departure_scale, tuple):   # code_nleave 11-20: (juvenile, adult) native scales\n'
        '            p_total, p_adult = p_total * departure_scale[0], p_adult * departure_scale[1]\n'
        '        else:\n'
        '            p_total, p_adult = p_total * departure_scale, p_adult * departure_scale\n')
sub(af, '    dep_scale_g = (None if departure_scale is None else\n'
        '                   jnp.ones((Ny, Nx), departure_scale.dtype).at[land_rows, land_cols].set(departure_scale))',
        '    _gs = lambda s_: jnp.ones((Ny, Nx), s_.dtype).at[land_rows, land_cols].set(s_)\n'
        '    dep_scale_g = (None if departure_scale is None else\n'
        '                   tuple(_gs(s_) for s_ in departure_scale) if isinstance(departure_scale, tuple) else _gs(departure_scale))')

# ---- natal_lik ----
nl = 'research/exp/invasion_sandbox/natal_lik.py'
s = open(R + nl, encoding='utf8').read()
old = ("    r = native_r if native_r is not None else (g('native_departure_r') if 'native_departure_r' in trace else None)\n"
       "    scale = (1.0 - r * cache['w_nat']) if r is not None else jnp.ones(NL)\n")
assert s.count(old) == 2
i1 = s.index(old)
i2 = s.index(old, i1 + 1)
new1 = old + ("    scale_j = scale_a = scale\n"
              "    if native_r is None and 'native_nu_juv' in trace:   # code_nleave 11-20: age-specific nu\n"
              "        scale_j = 1.0 - g('native_nu_juv') * cache['w_nat']\n"
              "        scale_a = 1.0 - g('native_nu_ad') * cache['w_nat']\n")
new2 = old + ("    if native_r is None and 'native_nu_ad' in trace:   # code_nleave 11-20\n"
              "        scale = 1.0 - g('native_nu_ad') * cache['w_nat']\n")
s = s[:i2] + new2 + s[i2 + len(old):]
s = s[:i1] + new1 + s[i1 + len(old):]
for a_, b_ in [("_pv[0], _pv[1], _u) * scale[c]", "_pv[0], _pv[1], _u) * scale_j[c]"),
               ("        p = _p_veit(Ntot[t - 1, c], K[t, c], scale[c])", "        p = _p_veit(Ntot[t - 1, c], K[t, c], scale_j[c])"),
               ("_imv_setup(trace, g, cache, T, Ntot_ad, K, Sa, scale, _dc, sdest,",
                "_imv_setup(trace, g, cache, T, Ntot_ad, K, Sa, scale_a, _dc, sdest,"),
               ("_pv[2], _pv[3], _fx[1]) * scale[ca]; sa_t = Sa[ta]", "_pv[2], _pv[3], _fx[1]) * scale_a[ca]; sa_t = Sa[ta]"),
               ("            pa = _p_veit(Ntot_ad[ta - 1, ca], K[ta, ca], scale[ca])\n            sa_t = Sa[ta]",
                "            pa = _p_veit(Ntot_ad[ta - 1, ca], K[ta, ca], scale_a[ca])\n            sa_t = Sa[ta]")]:
    assert s.count(a_) == 1, a_
    s = s.replace(a_, b_)
open(R + nl, 'w', encoding='utf8').write(s)
print('ok', nl)

# ---- laplace_fit_diag ----
lf = 'research/exp/invasion_sandbox/laplace_fit_diag.py'
sub(lf, "        if 'native_departure_r' in trace:\n"
        "            _ns = jnp.asarray(sb.data['initpop_latent'])[R_, C_]; _w = _ns / jnp.maximum(jnp.max(_ns), 1e-12)\n"
        "            pa = pa * (1. - trace['native_departure_r']['value'] * _w)\n",
        "        if 'native_departure_r' in trace or 'native_nu_ad' in trace:\n"
        "            _ns = jnp.asarray(sb.data['initpop_latent'])[R_, C_]; _w = _ns / jnp.maximum(jnp.max(_ns), 1e-12)\n"
        "            pa = pa * (1. - trace['native_nu_ad' if 'native_nu_ad' in trace else 'native_departure_r']['value'] * _w)\n")
sub(lf, "    if getattr(ap, '_NATDEP', {}).get('pinned') is None and getattr(ap, '_NATDEP', {}).get('init') is not None:   # nucal: free nu start\n",
        "    if getattr(ap, 'NATIVE_LEAVE', False):   # code_nleave 11-20: native-core leaving sites start at native_leave.init\n"
        "        lat.pop('native_departure_r', None)\n"
        "        for _k, _v0 in zip(('juv', 'ad'), ap._NLV.get('init', [0.2, 0.1])):\n"
        "            if f'native_leave_{_k}' not in lat_init_keys:\n"
        "                lat[f'native_leave_{_k}'] = jnp.asarray(float(_v0))\n"
        "        print(json.dumps(dict(stage='native_leave_init', init=[float(lat['native_leave_juv']), float(lat['native_leave_ad'])])), flush=True)\n"
        "    elif getattr(ap, '_NATDEP', {}).get('pinned') is None and getattr(ap, '_NATDEP', {}).get('init') is not None:   # nucal: free nu start\n")
print('done')
