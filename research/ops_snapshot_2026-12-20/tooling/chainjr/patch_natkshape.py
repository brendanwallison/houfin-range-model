"""patch_natkshape1215: port of the 12-05 native-kernel SHAPE option (HOUFIN_NATK_SHAPE, default off) into a cand7jr5fl copy.
native shape a_n = a + NATK_SHAPE_SD * z_k, z_k ~ N(0, 1) per age (juv, ad), clipped to the shape table; native kernels built
with a_n (mean distance still introduced x exp(d_common + d_age)); z starts at 0. Off => byte-identical behaviour."""
import sys, pathlib
root = pathlib.Path(sys.argv[1]); ap = root / 'src/model/age_priors.py'; lf = root / 'research/exp/invasion_sandbox/laplace_fit_diag.py'
s = ap.read_bytes().decode('utf-8')
def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:80], s.count(a)); return s.replace(a, b)
s = rep(s, "NATK_SD = (float(_os_sk.environ.get('HOUFIN_NATK_SD_COMMON', '0.2')), float(_os_sk.environ.get('HOUFIN_NATK_SD_AGE', '0.1')))\n",
        "NATK_SD = (float(_os_sk.environ.get('HOUFIN_NATK_SD_COMMON', '0.2')), float(_os_sk.environ.get('HOUFIN_NATK_SD_AGE', '0.1')))\n"
        "# patch_natkshape1215 (default off): native shape a_n = a + NATK_SHAPE_SD z_k, z_k ~ N(0, 1) per age (port of the 12-05 option)\n"
        "NATK_SHAPE = _os_sk.environ.get('HOUFIN_NATK_SHAPE', '0') == '1'\n"
        "NATK_SHAPE_SD = float(_os_sk.environ.get('HOUFIN_NATK_SHAPE_SD', '0.1'))\n")
s = rep(s, "        s_n = {}\n        for k in ('juv', 'ad'):\n            _dn = numpyro.deterministic(f\"natk_mean_km_{k}\", dbar[k] * jnp.exp(_dcm + _dag[k]))\n            _an = float(base[k][0]) * jnp.exp(ta[k])\n",
        "        s_n = {}; a_n = {}\n        for k in ('juv', 'ad'):\n            _dn = numpyro.deterministic(f\"natk_mean_km_{k}\", dbar[k] * jnp.exp(_dcm + _dag[k]))\n            _an = float(base[k][0]) * jnp.exp(ta[k])\n"
        "            if NATK_SHAPE:   # patch_natkshape1215: native shape deviation, kept inside the table's a range\n"
        "                _agn = _LKT['a_grid']\n"
        "                _an = numpyro.deterministic(f\"natk_shape_{k}\", jnp.clip(_an + NATK_SHAPE_SD * numpyro.sample(f\"natk_shape_z_{k}\", dist.Normal(0.0, 1.0)),\n"
        "                                                                       float(_agn[0]) + 1e-3, float(_agn[-1]) - 1e-3))\n"
        "            a_n[k] = _an\n")
s = rep(s, "    ms_n = None if s_n is None else {k: _lk_master(float(base[k][0]) * jnp.exp(ta[k]), jnp.log(float(base[k][1])) + s_n[k]) for k in ('juv', 'ad')}\n",
        "    ms_n = None if s_n is None else {k: _lk_master(a_n[k], jnp.log(float(base[k][1])) + s_n[k]) for k in ('juv', 'ad')}   # patch_natkshape1215: a_n = shared shape unless NATK_SHAPE\n")
ap.write_bytes(s.encode('utf-8'))
t = lf.read_bytes().decode('utf-8')
t = rep(t, "        for _k in ('natk_dlog_common', 'natk_dlog_juv', 'natk_dlog_ad'):",
        "        for _k in ('natk_dlog_common', 'natk_dlog_juv', 'natk_dlog_ad') + (('natk_shape_z_juv', 'natk_shape_z_ad') if getattr(ap, 'NATK_SHAPE', False) else ()):   # patch_natkshape1215")
lf.write_bytes(t.encode('utf-8')); print('patched', root)
