"""patch_intromix (12-15): NATIVE -> INTRODUCED TEMPORAL MIXTURE (replaces the multiplicative intro ramp, patch_introramp).

The founders were native-stock birds: early birds outside the native core behave like natives and shift to introduced
behaviour over time, a mixture in time like the existing mixture in space. The native weight w(cell) =
native_departure_weight_grid(initpop_latent) sets BOTH the departure scale (1 - nu_age w) and the native-kernel share
iota = w. With the mixture on, every reader uses

    w_t = w + (1 - w) rho(t),   rho(t) = 1 (all native) early -> 0 (static spatial mixture) late

    logistic (default): rho(t) = 1 - 1 / (1 + exp(-(year - T_MID) / TAU))   (replicator dp/dt = s p (1 - p); smooth)
    linear:             rho(t) = clip((Y2 - year) / (Y2 - Y1), 0, 1)

so the departure scale is 1 - nu_age w_t = dep_scale - nu_age (1 - w) rho_t and the kernel share is w_t. No new magnitude
parameter. rho is exposed as the deterministic 'intro_mix_rho' (length T over data['years']); the natal and BBL likelihoods
read it from the trace. The spin-up is unchanged (rho is not applied there).

Env: HOUFIN_INTRO_MIX=1 (default off); HOUFIN_INTRO_MIX_FORM=logistic|linear; HOUFIN_INTRO_MIX_TMID [1960],
HOUFIN_INTRO_MIX_TAU [4.0]; HOUFIN_INTRO_MIX_Y1 [1960], HOUFIN_INTRO_MIX_Y2 [1975]; hook (untested, default off):
HOUFIN_INTRO_MIX_TMID_SD > 0 -> T_MID = TMID + sd z, z = intro_mix_tmid_z ~ N(0, 1).

usage: patch_intromix.py <code_tree>
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def rep(s, a, b, n=1):
    c = s.count(a)
    assert c == n, (c, n, a[:120])
    return s.replace(a, b)


def edit(rel, fn):
    p = root / rel
    s = p.read_bytes().decode('utf-8')
    s2 = fn(s)
    assert s2 != s, rel
    p.write_bytes(s2.encode('utf-8'))
    print('patched', rel)


# ---------------------------------------------------------------- age_priors
def ap(s):
    s = rep(s, "import os as _os_sk\n",
            "import os as _os_sk\n"
            "INTRO_MIX = _os_sk.environ.get('HOUFIN_INTRO_MIX', '0') == '1'   # patch_intromix 12-15: native -> introduced in time\n"
            "INTRO_MIX_FORM = _os_sk.environ.get('HOUFIN_INTRO_MIX_FORM', 'logistic')\n"
            "INTRO_MIX_TMID = float(_os_sk.environ.get('HOUFIN_INTRO_MIX_TMID', '1960'))\n"
            "INTRO_MIX_TAU = float(_os_sk.environ.get('HOUFIN_INTRO_MIX_TAU', '4.0'))\n"
            "INTRO_MIX_TMID_SD = float(_os_sk.environ.get('HOUFIN_INTRO_MIX_TMID_SD', '0'))\n"
            "INTRO_MIX_Y1 = float(_os_sk.environ.get('HOUFIN_INTRO_MIX_Y1', '1960'))\n"
            "INTRO_MIX_Y2 = float(_os_sk.environ.get('HOUFIN_INTRO_MIX_Y2', '1975'))\n"
            "if INTRO_MIX_FORM not in ('logistic', 'linear'):\n"
            "    raise ValueError(f'HOUFIN_INTRO_MIX_FORM {INTRO_MIX_FORM!r}')\n")
    s = rep(s, "    departure_scale = None\n",
            "    departure_scale = None\n"
            "    _IM_NU = []   # patch_intromix: per-age native nu (juv, ad) for the forward's time-varying scale\n")
    s = rep(s, "                _sc.append(1.0 - _nu * _w)\n",
            "                _sc.append(1.0 - _nu * _w)\n"
            "                _IM_NU.append(_nu)   # patch_intromix\n")
    s = rep(s, "                   _kern['ad_n'], _kern['ade_n'], Q_flat_n, Qa_flat_n)\n",
            "                   _kern['ad_n'], _kern['ade_n'], Q_flat_n, Qa_flat_n)\n"
            "    intro_mix_in = None\n"
            "    if INTRO_MIX:   # patch_intromix 12-15: w_t = w + (1 - w) rho(t) for departure scale AND kernel share\n"
            "        if natk_in is None or len(_IM_NU) != 2 or not isinstance(departure_scale, tuple) or len(departure_scale) != 2:\n"
            "            raise NotImplementedError('intro_mix needs native_leave (per-age nu) and the native kernel set (patch_natk)')\n"
            "        _yim = jnp.asarray(data['years']).astype(jnp.float64)\n"
            "        if _yim.shape[0] != int(time):\n"
            "            raise ValueError(f\"intro_mix: {_yim.shape[0]} years vs time {time}\")\n"
            "        if INTRO_MIX_FORM == 'linear':\n"
            "            if not INTRO_MIX_Y2 > INTRO_MIX_Y1:\n"
            "                raise ValueError('intro_mix linear: Y2 must exceed Y1')\n"
            "            _rim = jnp.clip((INTRO_MIX_Y2 - _yim) / (INTRO_MIX_Y2 - INTRO_MIX_Y1), 0.0, 1.0)\n"
            "        else:\n"
            "            _tmid = jnp.asarray(INTRO_MIX_TMID, jnp.float64)\n"
            "            if INTRO_MIX_TMID_SD > 0:   # hook (untested): learnable midpoint, zero start = TMID\n"
            "                _tmid = numpyro.deterministic('intro_mix_tmid', _tmid + INTRO_MIX_TMID_SD * numpyro.sample('intro_mix_tmid_z', dist.Normal(0.0, 1.0)))\n"
            "            _rim = jnn.sigmoid(-(_yim - _tmid) / INTRO_MIX_TAU)   # = 1 - 1 / (1 + exp(-(year - T_MID) / TAU))\n"
            "        _rim = numpyro.deterministic('intro_mix_rho', _rim)\n"
            "        intro_mix_in = (_rim, _IM_NU[0], _IM_NU[1])\n")
    s = rep(s, "        **({} if natk_in is None else {'native_kernels': _o.get('natk', natk_in)}),\n",
            "        **({} if natk_in is None else {'native_kernels': _o.get('natk', natk_in)}),\n"
            "        **({} if intro_mix_in is None else {'intro_mix': _o.get('mix', intro_mix_in)}),   # patch_intromix\n")
    s = rep(s, "                   time=_S, inv_t=_S + 1000)\n",
            "                   time=_S, inv_t=_S + 1000)\n"
            "        _ov['mix'] = None   # patch_intromix: the spin-up keeps the static spatial mixture (unchanged)\n")
    return s


# ---------------------------------------------------------------- age_forward
def af(s):
    s = rep(s, "    departure_scale=None,\n    process_noise_low_density=None,\n",
            "    departure_scale=None,\n    intro_mix=None,\n    process_noise_low_density=None,\n")
    s = rep(s, "        adj_pieces_fft_n = adult_journey_pieces_fft(_nk_juv, _nk_ad)\n",
            "        adj_pieces_fft_n = adult_journey_pieces_fft(_nk_juv, _nk_ad)\n"
            "    if intro_mix is not None:   # patch_intromix 12-15: (rho (T,), nu_juv, nu_ad); w_t = w + (1 - w) rho_t\n"
            "        if native_kernels is None or not isinstance(dep_scale_g, tuple) or len(dep_scale_g) != 2:\n"
            "            raise NotImplementedError('intro_mix: native kernels and (juvenile, adult) native scales only')\n"
            "        _im_rho = jnp.asarray(intro_mix[0], zero_grid.dtype)\n"
            "        _im_lm = (land_mask > 0.5).astype(zero_grid.dtype)\n")
    s = rep(s, "    def step(pools, t):\n        N_a, N_j, psi = pools[:3]\n",
            "    def step(pools, t):\n        N_a, N_j, psi = pools[:3]\n"
            "        dep_scale_t = dep_scale_g\n"
            "        _nk_iota_t = _nk_iota if native_kernels is not None else None\n"
            "        if intro_mix is not None:   # patch_intromix: scale 1 - nu w_t = dep_scale - nu (1 - w) rho_t; share iota_t = w_t\n"
            "            _om = (1.0 - _nk_iota) * _im_rho[jnp.minimum(t, _im_rho.shape[0] - 1)] * _im_lm\n"
            "            dep_scale_t = (dep_scale_g[0] - intro_mix[1] * _om, dep_scale_g[1] - intro_mix[2] * _om)\n"
            "            _nk_iota_t = _nk_iota + _om\n")
    s = rep(s, "            departure_scale=dep_scale_g,\n", "            departure_scale=dep_scale_t,\n")
    s = rep(s, "departure_scale=(dep_scale_g if adult_resident is None else _res_dep_scale(dep_scale_g, N_a, R_res)),",
            "departure_scale=(dep_scale_t if adult_resident is None else _res_dep_scale(dep_scale_t, N_a, R_res)),", 2)
    s = rep(s, "origin_scale=(None if native_kernels is None else 1.0 - _nk_iota))",
            "origin_scale=(None if native_kernels is None else 1.0 - _nk_iota_t))")
    s = rep(s, "return_pieces=True, origin_scale=_nk_iota)", "return_pieces=True, origin_scale=_nk_iota_t)")
    assert s.count('origin_scale=_nk_iota)') == 0 and s.count('1.0 - _nk_iota))') == 0 and s.count('departure_scale=dep_scale_g') == 0 and s.count('(dep_scale_g if') == 0, 'unpatched reader'
    return s


# ---------------------------------------------------------------- laplace_fit_diag (BBL)
def lfd(s):
    s = rep(s, "            _w = jnp.asarray(ap.native_departure_weight_grid(sb.data['initpop_latent'])[R_, C_])   # code_nleave 11-20\n",
            "            _w = jnp.asarray(ap.native_departure_weight_grid(sb.data['initpop_latent'])[R_, C_])   # code_nleave 11-20\n"
            "            if 'intro_mix_rho' in trace:   # patch_intromix: w_t = w + (1 - w) rho_t, (T, NL) like pa\n"
            "                _rh = jnp.asarray(trace['intro_mix_rho']['value']); assert _rh.shape[0] == T\n"
            "                _w = _w[None] + (1. - _w[None]) * _rh[:, None]\n")
    s = rep(s, "            _iot = jnp.asarray(ap.native_departure_weight_grid(sb.data['initpop_latent'])[R_, C_])\n",
            "            _iot = jnp.asarray(ap.native_departure_weight_grid(sb.data['initpop_latent'])[R_, C_])\n"
            "            if 'intro_mix_rho' in trace:   # patch_intromix: kernel share w_t per year, (T, NL)\n"
            "                _rh = jnp.asarray(trace['intro_mix_rho']['value']); assert _rh.shape[0] == T\n"
            "                _iot = _iot[None] + (1. - _iot[None]) * _rh[:, None]\n")
    s = rep(s, "            t = jnp.clip(ST - j + 1, 1, T - 1); p = pa[t][:, None, :]                        # (nS, 1, NL)\n",
            "            t = jnp.clip(ST - j + 1, 1, T - 1); p = pa[t][:, None, :]                        # (nS, 1, NL)\n"
            "            _iotj = (None if not _natk else (_iot if _iot.ndim == 1 else _iot[t][:, None, :]))   # patch_intromix: year t share\n")
    # the three move branches inside the j loop
    s = rep(s, "                    G = (1. - p) * G + p * ((1. - _iot) * mv / (edge_l + 1e-6)\n"
               "                                            + _iot * sum(",
            "                    G = (1. - p) * G + p * ((1. - _iotj) * mv / (edge_l + 1e-6)\n"
            "                                            + _iotj * sum(")
    s = rep(s, "G = (1. - p) * G + p * ((1. - _iot) * corr(_GT) / (edge_l + 1e-6) + _iot * corr(_GT, kf_n) / (edge_nl + 1e-6))",
            "G = (1. - p) * G + p * ((1. - _iotj) * corr(_GT) / (edge_l + 1e-6) + _iotj * corr(_GT, kf_n) / (edge_nl + 1e-6))")
    s = rep(s, "G = (1. - p) * G + p * ((1. - _iot) * corr(G) / (edge_l + 1e-6) + _iot * corr(G, kf_n) / (edge_nl + 1e-6))",
            "G = (1. - p) * G + p * ((1. - _iotj) * corr(G) / (edge_l + 1e-6) + _iotj * corr(G, kf_n) / (edge_nl + 1e-6))")
    return s


# ---------------------------------------------------------------- natal_lik
HELP = '''

def _w_time(cache, trace, g, T):
    """patch_intromix: the native weight per record year, w_t = w + (1 - w) rho_t (T, NL) when 'intro_mix_rho' is traced,
    else the static (NL,) weight."""
    w = cache['w_nat']
    if 'intro_mix_rho' not in trace:
        return w
    rh = jnp.asarray(g('intro_mix_rho'))
    assert rh.shape[0] == T, (rh.shape, T)
    return w[None] + (1.0 - w[None]) * rh[:, None]


def _ix(s, tt, cc):
    """patch_intromix: s[cc] for a static (NL,) field, s[tt, cc] for a per-year (T, NL) field."""
    return s[tt, cc] if s.ndim == 2 else s[cc]


def _p_veit('''


def nl(s):
    s = rep(s, "\n\ndef _p_veit(", HELP)
    # _imv_setup: departure and kernel share per year
    s = rep(s, "* scale[None, :]\n", "* (scale if scale.ndim == 2 else scale[None, :])\n")
    s = rep(s, "_pv[2], _pv[3], _u), scale[None, :], _af.DEPF_AD",
            "_pv[2], _pv[3], _u), (scale if scale.ndim == 2 else scale[None, :]), _af.DEPF_AD")
    s = rep(s, "        pa_all = _p_veit(Nc, K, scale[None, :])\n",
            "        pa_all = _p_veit(Nc, K, scale if scale.ndim == 2 else scale[None, :])\n")
    s = rep(s, "        _iot = cache['w_nat']                                                         # (NL,)\n",
            "        _iot = _w_time(cache, trace, g, T)                                            # (NL,) or (T, NL) patch_intromix\n")
    s = rep(s, "            mv = _set_mv(disp * (1.0 - _iot), edge, Pf, Qa[ty], ty) + _set_mv(disp * _iot, edge_n, Pf_n, Qa_land_n[ty], ty)\n",
            "            _iy = _iot if _iot.ndim == 1 else _iot[ty]   # patch_intromix: (n, NL) share at each record's year\n"
            "            mv = _set_mv(disp * (1.0 - _iy), edge, Pf, Qa[ty], ty) + _set_mv(disp * _iy, edge_n, Pf_n, Qa_land_n[ty], ty)\n")
    # natal_nll: per-year scales and shares
    s = rep(s, "        scale_j = 1.0 - g('native_nu_juv') * cache['w_nat']\n"
               "        scale_a = 1.0 - g('native_nu_ad') * cache['w_nat']\n",
            "        _wnt = _w_time(cache, trace, g, T)   # patch_intromix\n"
            "        scale_j = 1.0 - g('native_nu_juv') * _wnt\n"
            "        scale_a = 1.0 - g('native_nu_ad') * _wnt\n")
    s = rep(s, "scale_j[c]", "_ix(scale_j, t, c)", 3)
    s = rep(s, "scale_a[ca]", "_ix(scale_a, ta, ca)", 3)
    s = rep(s, "_ioc = cache['w_nat'][c].astype(Q.dtype)", "_ioc = _ix(_w_time(cache, trace, g, T), t, c).astype(Q.dtype)")
    s = rep(s, "_ioa = cache['w_nat'][ca].astype(Q.dtype)", "_ioa = _ix(_w_time(cache, trace, g, T), ta, ca).astype(Q.dtype)")
    # adult_departure_constants
    s = rep(s, "        scale = 1.0 - g('native_nu_ad') * cache['w_nat']\n",
            "        scale = 1.0 - g('native_nu_ad') * _w_time(cache, trace, g, T)   # patch_intromix\n")
    s = rep(s, "    return _np.asarray(_p_veit(Ntot[ta - 1, ca], K[ta, ca], scale[ca]))",
            "    return _np.asarray(_p_veit(Ntot[ta - 1, ca], K[ta, ca], _ix(scale, ta, ca)))")
    return s


edit('src/model/age_priors.py', ap)
edit('src/model/age_forward.py', af)
edit('research/exp/invasion_sandbox/laplace_fit_diag.py', lfd)
edit('research/exp/invasion_sandbox/natal_lik.py', nl)
print('ok')
