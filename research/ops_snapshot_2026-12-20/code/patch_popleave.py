"""patch_popleave 12-04 (user: "obvious bug, fix it"): adult leaving priors on the WHOLE adult population (HOUFIN_POP_LEAVE_PRIOR=1, default off).

The adult leaving priors native IG(15, 1.6) / outside IG(15, 2.4) were written for all adults. Since the resident/mobile split
(HOUFIN_ADULT_RES=1) the sampled native_leave_ad / else_leave_ad set the leaving of MOBILE adults only. With the flag on, each
adult IG density is evaluated at L_pop = (1 - psi) L_mobile, psi = adult_res_rho (resident share of recruits). Implemented as a
correction factor  log IG(L_pop) - log IG(L_mobile)  next to the unchanged IG sample site, so the joint density over
(L_mobile, psi) is IG(L_pop; a, b) x Beta(psi; 14, 6) x (rest): a prior on the derived quantity, no change-of-variables
Jacobian (the MAP objective has none anyway; the SMC target is this density, well defined and proper in L_mobile for psi < 1).
Juvenile priors unchanged (no type).  usage: python patch_popleave.py TREE
"""
import sys, pathlib
T = pathlib.Path(sys.argv[1]) / 'src/model/age_priors.py'
s = T.read_text()

def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)

rep("ADULT_RES_BETA = (14.0, 6.0)\n",
    "ADULT_RES_BETA = (14.0, 6.0)\n"
    "# patch_popleave 12-04 (default off): adult leaving IG priors on the whole-population leaving (1 - psi) L_mobile; see the sites\n"
    "POP_LEAVE_PRIOR = _os_sk.environ.get('HOUFIN_POP_LEAVE_PRIOR', '0') == '1'\n"
    "if POP_LEAVE_PRIOR and not ADULT_RES:\n"
    "    raise ValueError('HOUFIN_POP_LEAVE_PRIOR needs HOUFIN_ADULT_RES=1 (it re-bases the adult prior on the mobile share)')\n")

HELP = (
    "                if POP_LEAVE_PRIOR and _ak == 'ad':   # patch_popleave 12-04: the prior is on ALL adults, L_pop = (1 - psi) L_mobile;\n"
    "                    # density IG(L_pop; a, b) as a factor on (L_mobile, psi) beside psi's Beta(14, 6); no Jacobian (prior on a derived quantity)\n"
    "                    _Lp = numpyro.deterministic('{tag}', (1.0 - _res_in) * {L})\n"
    "                    numpyro.factor('{tag}_prior', dist.InverseGamma({a}, {b}).log_prob(jnp.maximum(_Lp, 1e-9))\n"
    "                                   - dist.InverseGamma({a}, {b}).log_prob({L}))\n")

# outside native range (else_param = leave): sampled else_leave_ad
rep('                _Lo = numpyro.sample(f"else_leave_{_ak}", dist.InverseGamma(_ea, _eb))\n',
    '                _Lo = numpyro.sample(f"else_leave_{_ak}", dist.InverseGamma(_ea, _eb))\n'
    + HELP.format(tag='else_leave_pop_ad', L='_Lo', a='_ea', b='_eb'))
# native core: sampled native_leave_ad
rep('                _L = numpyro.sample(f"native_leave_{_ak}", dist.InverseGamma(_al, _be))\n',
    '                _L = numpyro.sample(f"native_leave_{_ak}", dist.InverseGamma(_al, _be))\n'
    + HELP.format(tag='native_leave_pop_ad', L='_L', a='_al', b='_be'))
T.write_text(s)
print('patched', T)
