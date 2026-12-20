"""patch_intromix_learn (12-15): learnable midpoint AND width for the native -> introduced temporal mixture.
Applied AFTER patch_intromix.py (strict superset: both new hooks default off, so behaviour is unchanged unless set).

    T_MID = TMID + TMID_SD * z_t,          z_t   ~ N(0, 1)   (HOUFIN_INTRO_MIX_TMID_SD > 0; existing hook, now zero-started)
    TAU   = TAU * exp(TAU_LSD * z_tau),    z_tau ~ N(0, 1)   (HOUFIN_INTRO_MIX_TAU_LSD > 0; new)

User decision 12-15 (no sharp switch, no distance-trend term): TMID 1960, TMID_SD 3 (90% 1955-1965); TAU 6, TAU_LSD .25
(median 6 y, 90% ~4-9 y). Logistic form, one weight w_t for departure and kernel share, spin-up unchanged (patch_intromix).
laplace_fit_diag starts both z sites at 0 (not a prior draw).

usage: patch_intromix_learn.py <code_tree already patched by patch_intromix.py>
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
    assert 'patch_intromix' in s, f'{rel}: apply patch_intromix.py first'
    s2 = fn(s)
    assert s2 != s, rel
    p.write_bytes(s2.encode('utf-8'))
    print('patched', rel)


def ap(s):
    s = rep(s, "INTRO_MIX_TMID_SD = float(_os_sk.environ.get('HOUFIN_INTRO_MIX_TMID_SD', '0'))\n",
            "INTRO_MIX_TMID_SD = float(_os_sk.environ.get('HOUFIN_INTRO_MIX_TMID_SD', '0'))\n"
            "INTRO_MIX_TAU_LSD = float(_os_sk.environ.get('HOUFIN_INTRO_MIX_TAU_LSD', '0'))   # patch_intromix_learn: log-sd of TAU\n")
    s = rep(s, "            if INTRO_MIX_TMID_SD > 0:   # hook (untested): learnable midpoint, zero start = TMID\n",
            "            if INTRO_MIX_TMID_SD > 0:   # patch_intromix_learn: learnable midpoint T_MID = TMID + sd z_t, zero start\n")
    s = rep(s, "            _rim = jnn.sigmoid(-(_yim - _tmid) / INTRO_MIX_TAU)   # = 1 - 1 / (1 + exp(-(year - T_MID) / TAU))\n",
            "            _tau = jnp.asarray(INTRO_MIX_TAU, jnp.float64)\n"
            "            if INTRO_MIX_TAU_LSD > 0:   # patch_intromix_learn: learnable width TAU = TAU0 exp(lsd z_tau), zero start\n"
            "                _tau = numpyro.deterministic('intro_mix_tau', _tau * jnp.exp(INTRO_MIX_TAU_LSD * numpyro.sample('intro_mix_tau_z', dist.Normal(0.0, 1.0))))\n"
            "            _rim = jnn.sigmoid(-(_yim - _tmid) / _tau)   # = 1 - 1 / (1 + exp(-(year - T_MID) / TAU))\n")
    return s


def lfd(s):
    a = ("    if getattr(ap, 'NATK', False):   # patch_natk: native deviations start at 0 (native kernels = introduced), not a prior draw\n")
    s = rep(s, a,
            "    if getattr(ap, 'INTRO_MIX', False):   # patch_intromix_learn: midpoint / width z sites start at 0 (= TMID, TAU), not a prior draw\n"
            "        for _k, _on in (('intro_mix_tmid_z', getattr(ap, 'INTRO_MIX_TMID_SD', 0) > 0), ('intro_mix_tau_z', getattr(ap, 'INTRO_MIX_TAU_LSD', 0) > 0)):\n"
            "            if _on and _k not in lat_init_keys:\n"
            "                lat[_k] = jnp.asarray(0.0)\n"
            "                print(json.dumps(dict(stage='intro_mix_init', site=_k, init=0.0, in_lat=True)), flush=True)\n"
            + a)
    return s


edit('src/model/age_priors.py', ap)
edit('research/exp/invasion_sandbox/laplace_fit_diag.py', lfd)
print('ok')
