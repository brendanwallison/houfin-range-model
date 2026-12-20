# patch_herr (12-18, ledger 1096/1101): persistent habitat error in Z-space, HOUFIN_HERR=1.
# Z_true(c,t) = Z_DESK(c,t) + S_c + tau_t G_c ; S = Phi a V^T, G = Phi g V^T ; a, g ~ N(0, sd_p) per direction p,
# Phi = 135-km RBF basis (791), V = 12 leading directions of DESK two-seed error; sd from seed spread (community data).
import sys, re
root = sys.argv[1]
f = root + '/src/model/age_fields.py'; s = open(f, encoding='utf-8', newline='').read()
a1 = "    compounding_pk=None,   # patch_pcpk1125"
assert s.count(a1) == 1
s = s.replace(a1, "    herr=None,             # patch_herr 12-18: (S (N,M), G (N,M), tau (time,), tau_ref) persistent Z error\n" + a1)
a2 = "    onset_t = disease_onset_timestep(disease)\n"
assert s.count(a2) == 1
s = s.replace(a2, a2 + "    if herr is not None:   # patch_herr: Z_ref (1996-2025 mean) carries the static error and the drift's window mean\n"
              "        _hS, _hG, _htau, _htref = herr\n"
              "        if split_readout is None:\n"
              "            raise NotImplementedError('patch_herr assumes readout.split')\n"
              "        split_readout = (split_readout[0] + _hS + _htref * _hG,) + tuple(split_readout[1:])\n")
a3 = "        z_t = lax.optimization_barrier(jnp.take(Z_gathered, t_idx, axis=0))\n"
assert s.count(a3) == 1
s = s.replace(a3, a3 + "        if herr is not None:\n            z_t = z_t + _hS + jnp.take(_htau, t_idx) * _hG\n")
open(f, 'w', encoding='utf-8', newline='').write(s)
f = root + '/src/model/age_priors.py'; s = open(f, encoding='utf-8', newline='').read()
b1 = "    def _pas(_po):\n"
assert s.count(b1) == 1
s = s.replace(b1, "    _herr_in = None\n"
 "    if __import__('os').environ.get('HOUFIN_HERR') == '1':   # patch_herr 12-18\n"
 "        _hb = np.load(__import__('os').environ['HOUFIN_HERR_BASIS'])\n"
 "        _hk = int(__import__('os').environ.get('HOUFIN_HERR_K', _hb['V'].shape[1])); _hsc = float(__import__('os').environ.get('HOUFIN_HERR_SCALE', '1'))\n"
 "        _hPhi, _hV = jnp.asarray(_hb['Phi']), jnp.asarray(_hb['V'][:, :_hk])\n"
 "        _ha = numpyro.sample('herr_a_raw', dist.Normal(0.0, 1.0).expand([_hPhi.shape[1], _hk]).to_event(2)) * (_hsc * jnp.asarray(_hb['sd_static'][:_hk]))\n"
 "        _hg = numpyro.sample('herr_g_raw', dist.Normal(0.0, 1.0).expand([_hPhi.shape[1], _hk]).to_event(2)) * (_hsc * jnp.asarray(_hb['sd_drift'][:_hk]))\n"
 "        _herr_in = (_hPhi @ (_ha @ _hV.T), _hPhi @ (_hg @ _hV.T), jnp.asarray(_hb['tau']), float(_hb['tau_ref']))\n"
 "        numpyro.deterministic('herr_static_rms', jnp.sqrt(jnp.mean(jnp.sum(_herr_in[0] ** 2, -1))))\n"
 "        numpyro.deterministic('herr_drift_rms', jnp.sqrt(jnp.mean(jnp.sum(_herr_in[1] ** 2, -1))))\n" + b1)
b2 = "        compounding_pk=_pcpk_in,\n"
assert s.count(b2) == 1
s = s.replace(b2, b2 + "        herr=_herr_in,\n")
open(f, 'w', encoding='utf-8', newline='').write(s)
print('patched', root)
