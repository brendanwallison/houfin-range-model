"""patch_lratio 12-10 (user: western native leaving level not credible; natives ARE more sedentary; treat adults and juveniles alike).
HOUFIN_LEAVE_RATIO=1 (needs HOUFIN_LEAVE_REAL=1; default off): the two NATIVE realized-leaving IG priors are replaced by a prior on
log(realized native / realized introduced leaving) ~ Normal(log .67, .25) per age (95 % ratio .41-1.09); introduced IG priors unchanged.
Off -> byte-identical."""
import sys
p = sys.argv[1]; s = open(p).read()
a = "LEAVE_REAL = _os_sk.environ.get('HOUFIN_LEAVE_REAL', '0') == '1'   # A1 exact (12-08): leaving priors on realized leaving after settlement\n"
b = a + ("LEAVE_RATIO = _os_sk.environ.get('HOUFIN_LEAVE_RATIO', '0') == '1'   # patch_lratio 12-10: native leaving prior on the native / introduced ratio\n"
         "LEAVE_RATIO_MU = float(_os_sk.environ.get('HOUFIN_LEAVE_RATIO_MED', '0.67')); LEAVE_RATIO_SD = float(_os_sk.environ.get('HOUFIN_LEAVE_RATIO_SD', '0.25'))\n"
         "if LEAVE_RATIO and not LEAVE_REAL:\n"
         "    raise ValueError('HOUFIN_LEAVE_RATIO needs HOUFIN_LEAVE_REAL=1')\n")
assert s.count(a) == 1; s = s.replace(a, b)
a = "        _a1 = []\n        for (_rg, _ak), (_X0, _ia, _ib, _needR) in sorted(_A1X.items()):\n"
assert s.count(a) == 1; s = s.replace(a, "        _a1 = []; _XR = {}\n        for (_rg, _ak), (_X0, _ia, _ib, _needR) in sorted(_A1X.items()):\n")
a = ("            _Xr = numpyro.deterministic(f'leave_real_{_rg}_{_ak}', _r * _X)\n"
     "            _a1.append(dist.InverseGamma(_ia, _ib).log_prob(jnp.maximum(_Xr, 1e-9)) - dist.InverseGamma(_ia, _ib).log_prob(jnp.maximum(_X0, 1e-9)))\n"
     "        numpyro.factor('leave_real_prior', jnp.sum(jnp.stack(_a1)))\n")
b = ("            _Xr = numpyro.deterministic(f'leave_real_{_rg}_{_ak}', _r * _X)\n"
     "            _XR[(_rg, _ak)] = (_Xr, _X0, _ia, _ib)\n"
     "            if LEAVE_RATIO and _rg == 'nat':   # patch_lratio: replaced below\n"
     "                continue\n"
     "            _a1.append(dist.InverseGamma(_ia, _ib).log_prob(jnp.maximum(_Xr, 1e-9)) - dist.InverseGamma(_ia, _ib).log_prob(jnp.maximum(_X0, 1e-9)))\n"
     "        if LEAVE_RATIO:   # patch_lratio 12-10: log(native / introduced realized leaving) ~ N(log med, sd); cancels the native site's IG\n"
     "            for _ak in ('juv', 'ad'):\n"
     "                _Xn, _X0n, _na, _nb = _XR[('nat', _ak)]\n"
     "                _lq = numpyro.deterministic(f'leave_real_logratio_{_ak}', jnp.log(jnp.maximum(_Xn, 1e-12)) - jnp.log(jnp.maximum(_XR[('out', _ak)][0], 1e-12)))\n"
     "                _a1.append(dist.Normal(jnp.log(LEAVE_RATIO_MU), LEAVE_RATIO_SD).log_prob(_lq) - dist.InverseGamma(_na, _nb).log_prob(jnp.maximum(_X0n, 1e-9)))\n"
     "        numpyro.factor('leave_real_prior', jnp.sum(jnp.stack(_a1)))\n")
assert s.count(a) == 1; s = s.replace(a, b)
open(p, 'w').write(s); print('patched')
