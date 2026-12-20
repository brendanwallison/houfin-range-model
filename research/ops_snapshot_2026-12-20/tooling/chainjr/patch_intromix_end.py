"""patch_intromix_end (12-15, user): plain logistic mixture clock set by its rough start and a learnable end.
Applied AFTER patch_intromix.py + patch_intromix_learn.py (NOT patch_intromix_anchor). Strict superset: HOUFIN_INTRO_MIX_END
unset = unchanged; the older hooks stay in place and off.

    s(t) = L(t) = 1 / (1 + exp(-(t - T_MID) / TAU)),  rho = 1 - s  (the original unanchored form, no rescaling)
    s(START) = EPS (fixed), s(x) = 1 - EPS (learnable end):
        T_MID = (START + x) / 2,   TAU = (x - START) / (2 ln((1 - EPS) / EPS))
    x = XLOC + XSD z_end,  z_end ~ N(0, 1)   (one site; zero start in laplace_fit_diag; XSD default 2)

Env: HOUFIN_INTRO_MIX_END=1; HOUFIN_INTRO_MIX_START [1940], _EPS [0.01], _XLOC [1992], _XSD [2] (user 12-15 staged default: 1% start, 99% end, x ~ N(1992, 2); earlier .03 / 1980 / 5).
Defaults: START 1940, EPS .01 -> TAU = (x - 1940) / 9.190; at z = 0 T_MID 1966, TAU 5.6584.

usage: patch_intromix_end.py <code_tree>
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
    assert 'patch_intromix' in s, f'{rel}: apply patch_intromix.py and patch_intromix_learn.py first'
    assert 'patch_intromix_anchor' not in s, f'{rel}: not combined with patch_intromix_anchor'
    s2 = fn(s)
    assert s2 != s, rel
    p.write_bytes(s2.encode('utf-8'))
    print('patched', rel)


def ap(s):
    s = rep(s, "INTRO_MIX_TAU_LSD = float(_os_sk.environ.get('HOUFIN_INTRO_MIX_TAU_LSD', '0'))",
            "INTRO_MIX_END = _os_sk.environ.get('HOUFIN_INTRO_MIX_END', '0') == '1'   # patch_intromix_end: s(START) = EPS fixed, s(x) = 1 - EPS learnable\n"
            "INTRO_MIX_START = float(_os_sk.environ.get('HOUFIN_INTRO_MIX_START', '1940'))\n"
            "INTRO_MIX_EPS = float(_os_sk.environ.get('HOUFIN_INTRO_MIX_EPS', '0.01'))\n"
            "INTRO_MIX_XLOC = float(_os_sk.environ.get('HOUFIN_INTRO_MIX_XLOC', '1992'))\n"
            "INTRO_MIX_XSD = float(_os_sk.environ.get('HOUFIN_INTRO_MIX_XSD', '2'))\n"
            "INTRO_MIX_TAU_LSD = float(_os_sk.environ.get('HOUFIN_INTRO_MIX_TAU_LSD', '0'))")
    s = rep(s, "            _rim = jnn.sigmoid(-(_yim - _tmid) / _tau)   # = 1 - 1 / (1 + exp(-(year - T_MID) / TAU))\n",
            "            if INTRO_MIX_END:   # patch_intromix_end: T_MID = (START + x) / 2, TAU = (x - START) / (2 ln((1 - EPS) / EPS)), x = XLOC + XSD z_end\n"
            "                if INTRO_MIX_TMID_SD > 0 or INTRO_MIX_TAU_LSD > 0:\n"
            "                    raise NotImplementedError('intro_mix END form replaces the TMID_SD / TAU_LSD hooks')\n"
            "                if not 0.0 < INTRO_MIX_EPS < 0.5:\n"
            "                    raise ValueError('intro_mix END: EPS must be in (0, .5)')\n"
            "                _xe = numpyro.deterministic('intro_mix_end', INTRO_MIX_XLOC + INTRO_MIX_XSD * numpyro.sample('intro_mix_end_z', dist.Normal(0.0, 1.0)))\n"
            "                _tmid = numpyro.deterministic('intro_mix_tmid', 0.5 * (INTRO_MIX_START + _xe))\n"
            "                _tau = numpyro.deterministic('intro_mix_tau', jnp.maximum(_xe - INTRO_MIX_START, 1.0) / (2.0 * math.log((1.0 - INTRO_MIX_EPS) / INTRO_MIX_EPS)))   # x > START + 1 (z > -25 at defaults)\n"
            "            _rim = jnn.sigmoid(-(_yim - _tmid) / _tau)   # = 1 - 1 / (1 + exp(-(year - T_MID) / TAU))\n")
    return s


def lfd(s):
    a = "        for _k, _on in (('intro_mix_tmid_z', getattr(ap, 'INTRO_MIX_TMID_SD', 0) > 0), ('intro_mix_tau_z', getattr(ap, 'INTRO_MIX_TAU_LSD', 0) > 0)):\n"
    s = rep(s, a, "        for _k, _on in (('intro_mix_tmid_z', getattr(ap, 'INTRO_MIX_TMID_SD', 0) > 0), ('intro_mix_tau_z', getattr(ap, 'INTRO_MIX_TAU_LSD', 0) > 0),\n"
                  "                        ('intro_mix_end_z', getattr(ap, 'INTRO_MIX_END', False))):   # patch_intromix_end\n")
    return s


edit('src/model/age_priors.py', ap)
edit('research/exp/invasion_sandbox/laplace_fit_diag.py', lfd)
print('ok')
