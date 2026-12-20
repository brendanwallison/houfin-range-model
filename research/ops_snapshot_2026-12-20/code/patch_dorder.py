"""patch_dorder 12-10 (user: realized juvenile dispersal notably higher than adult, accounting for leaving, resident/mobile, distance, tail).
HOUFIN_DISP_ORDER=1 (needs HOUFIN_LEAVE_REAL=1; default off). Per lineage g in {native, introduced}:
  D_g,a = realized leaving (A1, incl. resident share / settlement) x mean mover distance of the learned kernel (home cell excluded; km)
  log(D_g,juv / D_g,ad) ~ N(log r0, s), r0 = 3, s = .35 (95 % 1.5-6.0).
Anchor: Fandos et al. 2023 Table S14 natal/breeding median-distance ratio, European passerines median 4.45 (IQR 1.8-6.7, 40/47 natal >
breeding); Greenfinch 3.8, House Sparrow 3.1, Tree Sparrow 2.8; 54-km leaving ratio 2.4 (12-04 synthesis). Off -> byte-identical."""
import sys
p = sys.argv[1]; s = open(p).read()
a = "if LEAVE_RATIO and not LEAVE_REAL:\n    raise ValueError('HOUFIN_LEAVE_RATIO needs HOUFIN_LEAVE_REAL=1')\n"
b = a + ("DISP_ORDER = _os_sk.environ.get('HOUFIN_DISP_ORDER', '0') == '1'   # patch_dorder 12-10: realized juvenile / adult displacement prior\n"
         "DISP_ORDER_R0 = float(_os_sk.environ.get('HOUFIN_DISP_ORDER_R0', '3.0')); DISP_ORDER_SD = float(_os_sk.environ.get('HOUFIN_DISP_ORDER_SD', '0.35'))\n"
         "if DISP_ORDER and not LEAVE_REAL:\n"
         "    raise ValueError('HOUFIN_DISP_ORDER needs HOUFIN_LEAVE_REAL=1')\n")
assert s.count(a) == 1; s = s.replace(a, b)
a = "        numpyro.factor('leave_real_prior', jnp.sum(jnp.stack(_a1)))\n"
b = a + ("        if DISP_ORDER:   # patch_dorder 12-10\n"
         "            _Hk, _Wk = _KK['out']['juv'][0].shape[-2:]\n"
         "            _iy = np.arange(_Hk); _iy = np.where(_iy > _Hk // 2, _iy - _Hk, _iy)\n"
         "            _ix = np.arange(_Wk); _ix = np.where(_ix > _Wk // 2, _ix - _Wk, _ix)\n"
         "            _dk = np.hypot(_iy[:, None], _ix[None, :]); _dist = jnp.asarray(54.0 * _dk); _mv = jnp.asarray((_dk > 0).astype(np.float64))\n"
         "            def _mmov(kr, w):\n"
         "                K = kr * jnp.asarray(w).reshape((-1, 1, 1)) if w is not None else kr\n"
         "                K = jnp.sum(K, axis=0) if K.ndim == 3 else K\n"
         "                return jnp.sum(K * _dist) / jnp.maximum(jnp.sum(K * _mv), 1e-300)\n"
         "            _do = []\n"
         "            for _rg in ('nat', 'out'):\n"
         "                _D = {}\n"
         "                for _ak in ('juv', 'ad'):\n"
         "                    _kr_, _ed, _ww = _KK[_rg][_ak]\n"
         "                    numpyro.deterministic(f'disp_mover_km_{_rg}_{_ak}', _mmov(_kr_, _ww))\n"
         "                    _D[_ak] = numpyro.deterministic(f'disp_real_km_{_rg}_{_ak}', _XR[(_rg, _ak)][0] * _mmov(_kr_, _ww))\n"
         "                _lq = numpyro.deterministic(f'disp_real_logratio_{_rg}', jnp.log(jnp.maximum(_D['juv'], 1e-12)) - jnp.log(jnp.maximum(_D['ad'], 1e-12)))\n"
         "                _do.append(dist.Normal(jnp.log(DISP_ORDER_R0), DISP_ORDER_SD).log_prob(_lq))\n"
         "            numpyro.factor('disp_order_prior', jnp.sum(jnp.stack(_do)))\n")
assert s.count(a) == 1; s = s.replace(a, b)
open(p, 'w').write(s); print('patched')
