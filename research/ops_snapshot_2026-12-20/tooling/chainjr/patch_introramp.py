"""patch_introramp1215 (default off): early introduced-range departure lower, ramping to the fitted value
(sedentary founders -> evolved dispersal / partial migration in the eastern population; Able & Belthoff 1998).
m_t = m0 + (1 - m0) * clip((year - Y1) / (Y2 - Y1), 0, 1); departure scale per cell and year x (1 - (1 - m_t)(1 - w)),
w = native-range departure weight (native cells w = 1 untouched), restricted to HOUFIN_INTRO_RAMP_MASK (east of 92 W). Applied to the (juvenile, adult) departure scales
before the resident split and the cap. HOUFIN_INTRO_RAMP=1 on; HOUFIN_INTRO_RAMP_M0 = fixed m0 (screen), else
log m0 ~ N(0, HOUFIN_INTRO_RAMP_SD [.3]); HOUFIN_INTRO_RAMP_Y1 [1960], _Y2 [1975]. Needs native_leave (tuple scales)."""
import sys, pathlib
root = pathlib.Path(sys.argv[1]); ap = root / 'src/model/age_priors.py'; af = root / 'src/model/age_forward.py'
def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:90], s.count(a)); return s.replace(a, b)
s = ap.read_bytes().decode('utf-8')
s = rep(s, "NATK = _os_sk.environ.get('HOUFIN_NATK', '0') == '1'\n",
        "NATK = _os_sk.environ.get('HOUFIN_NATK', '0') == '1'\n"
        "# patch_introramp1215 (default off): early introduced departure x m_t, ramping m0 -> 1 over Y1..Y2\n"
        "INTRO_RAMP = _os_sk.environ.get('HOUFIN_INTRO_RAMP', '0') == '1'\n")
s = rep(s, "            departure_scale = (_sc[0], _sc[1])\n",
        "            departure_scale = (_sc[0], _sc[1])\n"
        "            if INTRO_RAMP:   # patch_introramp1215\n"
        "                if _os_sk.environ.get('HOUFIN_INTRO_RAMP_M0'):\n"
        "                    _m0 = numpyro.deterministic('intro_ramp_m0', jnp.asarray(float(_os_sk.environ['HOUFIN_INTRO_RAMP_M0']), jnp.float64))\n"
        "                else:\n"
        "                    _m0 = numpyro.deterministic('intro_ramp_m0', jnp.exp(numpyro.sample('intro_ramp_logm0', dist.Normal(0.0, float(_os_sk.environ.get('HOUFIN_INTRO_RAMP_SD', '0.3'))))))\n"
        "                _y1 = float(_os_sk.environ.get('HOUFIN_INTRO_RAMP_Y1', '1960')); _y2 = float(_os_sk.environ.get('HOUFIN_INTRO_RAMP_Y2', '1975'))\n"
        "                _yr = jnp.asarray(data['years']).astype(jnp.float64)\n"
        "                _mz = np.load(_os_sk.environ['HOUFIN_INTRO_RAMP_MASK'])   # introduced-range mask (rows, cols, mask): east of 92 W\n"
        "                _mg = np.zeros(tuple(int(v) for v in _mz['shape'])); _mg[_mz['rows'], _mz['cols']] = _mz['mask']; assert _mg.shape == tuple(np.shape(data['land_mask'])), (_mg.shape, np.shape(data['land_mask']))\n"
        "                _intro_ramp = (numpyro.deterministic('intro_ramp_m', _m0 + (1.0 - _m0) * jnp.clip((_yr - _y1) / (_y2 - _y1), 0.0, 1.0)), jnp.asarray(_mg[land_rows, land_cols] * (1.0 - _w)))\n")
s = rep(s, "        departure_scale=departure_scale,\n        process_noise_low_density=",
        "        departure_scale=departure_scale,\n"
        "        departure_time_ramp=(_intro_ramp if INTRO_RAMP else None),   # patch_introramp1215\n"
        "        process_noise_low_density=")
# _intro_ramp must exist even when the native_leave block is skipped
s = rep(s, "    if DEPARTURE_GLOBAL:\n        g_dep = numpyro.sample(",
        "    if INTRO_RAMP and '_intro_ramp' not in dir():\n        raise NotImplementedError('intro_ramp needs native_leave (tuple departure scales)')\n"
        "    if DEPARTURE_GLOBAL:\n        g_dep = numpyro.sample(")
ap.write_bytes(s.encode('utf-8'))
t = af.read_bytes().decode('utf-8')
t = rep(t, "    departure_scale=None,\n    process_noise_low_density=None,\n",
        "    departure_scale=None,\n    departure_time_ramp=None,\n    process_noise_low_density=None,\n")
t = rep(t, "    dep_scale_g = (None if departure_scale is None else\n                   tuple(_gs(s_) for s_ in departure_scale) if isinstance(departure_scale, tuple) else _gs(departure_scale))\n",
        "    dep_scale_g = (None if departure_scale is None else\n                   tuple(_gs(s_) for s_ in departure_scale) if isinstance(departure_scale, tuple) else _gs(departure_scale))\n"
        "    if departure_time_ramp is not None:   # patch_introramp1215: (m_t (T,), introduced share (N_land,))\n"
        "        if not isinstance(dep_scale_g, tuple):\n            raise NotImplementedError('departure_time_ramp needs tuple departure scales')\n"
        "        _ramp_m = jnp.asarray(departure_time_ramp[0]); _ramp_w = zero_grid.at[land_rows, land_cols].set(departure_time_ramp[1])\n")
t = rep(t, "    def step(pools, t):\n        N_a, N_j, psi = pools[:3]\n",
        "    def step(pools, t):\n        N_a, N_j, psi = pools[:3]\n"
        "        dep_scale_t = dep_scale_g if departure_time_ramp is None else tuple(   # patch_introramp1215\n"
        "            g_ * (1.0 - (1.0 - _ramp_m[jnp.minimum(t, _ramp_m.shape[0] - 1)]) * _ramp_w) for g_ in dep_scale_g)\n")
t = rep(t, "            departure_scale=dep_scale_g,\n", "            departure_scale=dep_scale_t,\n")
t = rep(t, "departure_scale=(dep_scale_g if adult_resident is None else _res_dep_scale(dep_scale_g, N_a, R_res)),",
        "departure_scale=(dep_scale_t if adult_resident is None else _res_dep_scale(dep_scale_t, N_a, R_res)),", n=2)
af.write_bytes(t.encode('utf-8')); print('patched', root)
