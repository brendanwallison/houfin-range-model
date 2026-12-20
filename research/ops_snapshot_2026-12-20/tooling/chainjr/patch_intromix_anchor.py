"""patch_intromix_anchor (12-15, user): anchor the logistic mixture clock at the release year T0.
Applied AFTER patch_intromix.py + patch_intromix_learn.py (strict superset: HOUFIN_INTRO_MIX_T0 unset = the unanchored form).

    L(t) = 1 / (1 + exp(-(t - T_MID) / TAU)),  L0 = L(T0)  (same, possibly learned, T_MID and TAU)
    s(t) = (L(t) - L0) / (1 - L0) for year >= T0, 0 before;  rho(t) = 1 - s(t)
    HOUFIN_INTRO_MIX_T50=1 (amendment, user 12-15): the TMID / TMID_SD knobs give T50, the anchored curve's own 50% year;
    T_MID = T50 + TAU log(1 - 2 exp(-(T50 - T0) / TAU)) makes s(T50) = .5 exactly (deterministics intro_mix_t50, intro_mix_tmid_int;
    with TMID_SD > 0 the deterministic 'intro_mix_tmid' then also holds T50).

s is continuous at T0 (s(T0) = 0; only its slope kinks) and differentiable in T_MID and TAU everywhere.

usage: patch_intromix_anchor.py <code_tree>
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def rep(s, a, b, n=1):
    c = s.count(a)
    assert c == n, (c, n, a[:120])
    return s.replace(a, b)


p = root / 'src/model/age_priors.py'
s = p.read_bytes().decode('utf-8')
assert 'patch_intromix_learn' in s, 'apply patch_intromix.py and patch_intromix_learn.py first'
s = rep(s, "INTRO_MIX_TAU_LSD = float(_os_sk.environ.get('HOUFIN_INTRO_MIX_TAU_LSD', '0'))",
        "INTRO_MIX_T0 = (float(_os_sk.environ['HOUFIN_INTRO_MIX_T0']) if _os_sk.environ.get('HOUFIN_INTRO_MIX_T0') else None)   # patch_intromix_anchor\n"
        "INTRO_MIX_T50 = _os_sk.environ.get('HOUFIN_INTRO_MIX_T50', '0') == '1'   # patch_intromix_anchor: TMID knobs = the anchored curve's 50% year\n"
        "INTRO_MIX_TAU_LSD = float(_os_sk.environ.get('HOUFIN_INTRO_MIX_TAU_LSD', '0'))")
s = rep(s, "            _rim = jnn.sigmoid(-(_yim - _tmid) / _tau)   # = 1 - 1 / (1 + exp(-(year - T_MID) / TAU))\n",
        "            _rim = jnn.sigmoid(-(_yim - _tmid) / _tau)   # = 1 - 1 / (1 + exp(-(year - T_MID) / TAU))\n"
        "            if INTRO_MIX_T0 is not None:   # patch_intromix_anchor: s = (L - L0) / (1 - L0) from T0, 0 before; rho = 1 - s\n"
        "                if INTRO_MIX_T50:   # prior on T50 (s(T50) = .5): internal midpoint T_MID = T50 + TAU log(1 - 2 exp(-(T50 - T0) / TAU)), exact\n"
        "                    _t50 = numpyro.deterministic('intro_mix_t50', _tmid)\n"
        "                    _tmid = numpyro.deterministic('intro_mix_tmid_int', _t50 + _tau * jnp.log(jnp.maximum(1.0 - 2.0 * jnp.exp(-(_t50 - INTRO_MIX_T0) / _tau), 1e-9)))   # domain T50 - T0 > TAU ln 2 (whole prior); clamp far outside\n"
        "                _L0 = jnn.sigmoid((INTRO_MIX_T0 - _tmid) / _tau)\n"
        "                _s_im = jnp.where(_yim >= INTRO_MIX_T0, (jnn.sigmoid((_yim - _tmid) / _tau) - _L0) / (1.0 - _L0), 0.0)\n"
        "                _rim = 1.0 - _s_im\n")
p.write_bytes(s.encode('utf-8'))
print('patched src/model/age_priors.py\nok')
