"""natgrp.py PARAMS LABEL OUTDIR [variants]: movement-record (natal juvenile + adult) likelihood by group at a parameter set and at
fixed-parameter counterfactuals of native adult leaving. LOCALISATION ONLY (memory no-slice-costs): the counterfactual values are
not costs, they show which records pull native adult leaving up.

Groups: origin native (w_nat > .01 plus 80-km margin, as band_share.py 11-21) / outside x juvenile / adult x first gap / all gaps;
per group n, observed away share, predicted away share (1 - scored own-cell probability), summed log-likelihood.
Variants (comma list, default map,ratio,tie):
  map   : the parameter set as given
  ratio : native_leave_ad := native_leave_juv x else_leave_ad / else_leave_juv  (L^nat_A / L^nat_J = L^out_A / L^out_J)
  tie   : native adult departure takes the juvenile's native logit shift at w = 1:
          logit d_A = logit p0_A + (logit d_J - logit p0_J); native_leave_ad := d_A (1 - own_A)
The adult departure STATE constants are recomputed from each variant's own trace (as the fit's refresh loop keeps them consistent).
Writes OUTDIR/natgrp_LABEL_<variant>.json and OUTDIR/cf_LABEL_<variant>.npz (best_params copy with native_leave_ad replaced).
Run via ro20.sh (finalfig harness, cores 20-25). Check: map juv/adult LL vs the fit's result.json."""
import os, sys, json, types
import numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
import jax, jax.numpy as jnp
from core import ap, af
import natal_lik as _NLK0
PAR, LAB, OUTD = sys.argv[1:4]
VARS = (sys.argv[4] if len(sys.argv) > 4 else 'map,ratio,tie').split(',')
REC = '/work/07980/bwa386/ls6/houfin/research/takeover_claude/inits/nucal/natal_records_mayjul_enc_noapr_nativeadult.npz'
os.makedirs(OUTD, exist_ok=True)

# per-record LL: a diagnostic copy of natal_lik with ll_j / ll_a added to parts (no other change)
src = open(_NLK0.__file__).read()
for a_, b_ in (("parts['juv_own_share'] = _sc[2]", "parts['juv_own_share'] = _sc[2]; parts['juv_ll_rec'] = ll_j"),
               ("parts['adult_own_share'] = _sca[2]", "parts['adult_own_share'] = _sca[2]; parts['adult_ll_rec'] = ll_a")):
    assert src.count(a_) == 1, a_
    src = src.replace(a_, b_)
NLK = types.ModuleType('natal_lik_diag'); NLK.__file__ = _NLK0.__file__
exec(compile(src, _NLK0.__file__, 'exec'), NLK.__dict__)

M = core.Model(); sb = M.sb
_nr = np.load(REC)
_keys = ('land_rows', 'land_cols', 'juvenile_fft_kernel_stack', 'juvenile_edge_correction_stack', 'adult_fft_kernel',
         'adult_edge_correction', 'initpop_latent')
_keys = _keys + tuple(k for k in ('regk_mW', 'adult_fft_kernel_E', 'adult_edge_correction_E') if k in sb.data)
_dnp = {k: np.asarray(sb.data[k]) for k in _keys}
if 'regk_n_west' in sb.data:
    _dnp['regk_n_west'] = int(sb.data['regk_n_west'])
cache = NLK.build_cache(_dnp, np.asarray(sb.years), sb.latd, sb.lon, juv=_nr['juv'], adult=_nr['adult'], dtype=np.float64,
                        adult_journey=bool(getattr(ap, 'ADULT_JOURNEY', False)))
_RH = dict(ap._POP_SPEC.get('report_hyde') or {})
if _RH.get('enabled'):
    _h = np.asarray(np.load(_RH['file'])['h'], np.float64); cache['hyde'] = jnp.asarray(_h - float(np.median(_h)))
_LE = dict(dict(ap._POP_SPEC.get('encounter_type') or {}).get('live_effort') or {})
if _LE.get('enabled'):
    cache['effort'] = jnp.asarray(np.asarray(np.load(_LE['file'])['e'], np.float64))
hyde_pub = bool(_RH.get('natal_public_only', False)); imv = bool(dict(ap._POP_SPEC.get('natal') or {}).get('intermediate_moves', False))
enc = bool(getattr(ap, 'ENCOUNTER_TYPE', False)); assert enc
T = len(sb.years); sel = jnp.asarray(np.asarray(sb.rows) * sb.Nx + np.asarray(sb.cols)); NL = cache['NL']
wn = np.asarray(cache['w_nat']); la, lo = np.asarray(sb.latd), np.asarray(sb.lon)
corec = np.flatnonzero(wn > .01); NATIVE = wn > .01
for s in range(0, NL, 500):
    NATIVE[s:s + 500] |= NLK.hav(la[s:s + 500, None], lo[s:s + 500, None], la[None, corec], lo[None, corec]).min(1) <= 80.0
lg = lambda q: float(np.log(q) - np.log1p(-q)); sg = lambda z: float(1 / (1 + np.exp(-z)))

P0 = core.load_params(PAR)
with np.load(PAR) as z:
    FULL = {k: np.asarray(z[k]) for k in z.files}


def evaluate(P, tag):
    R = M.run(P, audit=False); trc = R['trc']
    g = lambda nm: float(np.asarray(trc[nm]['value'])) if nm in trc else float('nan')
    apc = jnp.asarray(NLK.adult_departure_constants(trc, cache, T, sel, t_offset=1))
    nll, parts = NLK.natal_nll(trc, cache, T, sel, gamma=jnp.asarray(0.0), adult_stay_logit=None, form='cell', t_offset=1, share=None,
                               return_parts=True, adult_fixed_p=apc, intermediate_moves=imv, hyde_public_only=hyde_pub, return_dist=True)
    out = dict(label=LAB, variant=tag, juv_ll=float(parts['juv_ll']), adult_ll=float(parts['adult_ll']),
               leave=dict(native_juv=g('native_leave_juv'), native_ad=(g('native_leave_ad') if 'native_leave_ad' in trc else g('native_leave_ad_tie')), else_juv=g('else_leave_juv'),
                          else_ad=g('else_leave_ad'), native_depart_juv=g('native_depart_juv'), native_depart_ad=g('native_depart_ad'),
                          p0_juv=g('depf_juv_c'), p0_ad=g('depf_ad_c'), nu_juv=g('native_nu_juv'), nu_ad=g('native_nu_ad'),
                          res_rho=g('adult_res_rho')))
    for age in ('juv', 'adult'):
        S = cache[age]; c = np.asarray(S['c']); d = np.asarray(S['d']); gap = np.asarray(S['gap_np'])
        own = np.asarray(parts[f'{age}_own_share']); llr = np.asarray(parts[f'{age}_ll_rec'])
        if tag == "map": np.savez(os.path.join(OUTD, f"rec_{LAB}_{age}.npz"), c=c, d=d, gap=gap, own=own, llr=llr, native=NATIVE[c])
        obs = (d != c).astype(float); pred = 1 - own; rows = {}
        for grp, m in (('native', NATIVE[c]), ('outside', ~NATIVE[c]), ('all', np.ones(c.size, bool))):
            for gl, gm_ in (('gap1', gap == 1), ('allgaps', np.ones(c.size, bool))):
                mm = m & gm_
                if mm.any():
                    rows[f'{grp}_{gl}'] = dict(n=int(mm.sum()), obs_away=round(float(obs[mm].mean()), 4),
                                               pred_away=round(float(pred[mm].mean()), 4), ll=round(float(llr[mm].sum()), 3),
                                               ll_away=round(float(llr[mm & (obs > 0)].sum()), 3),
                                               ll_own=round(float(llr[mm & (obs == 0)].sum()), 3))
        out[age] = rows
    return out, trc


res = {}
out0, trc0 = evaluate(P0, 'map'); res['map'] = out0
L = out0['leave']
own_ad1 = L['else_ad'] / L['p0_ad']           # 1 - own_A  (else leaving = p0 (1 - own))
cfv = dict(ratio=L['native_juv'] * L['else_ad'] / L['else_juv'],
           tie=sg(lg(L['p0_ad']) + lg(L['native_depart_juv']) - lg(L['p0_juv'])) * own_ad1)
print(json.dumps(dict(stage='cf_values', **cfv, own_ad1=own_ad1, own_juv1=L['else_juv'] / L['p0_juv'])), flush=True)
for v in VARS:
    if v == 'map':
        continue
    P = dict(P0); P['native_leave_ad'] = np.asarray(cfv[v])
    F = dict(FULL); F['native_leave_ad'] = np.asarray(cfv[v]); np.savez(os.path.join(OUTD, f'cf_{LAB}_{v}.npz'), **F)
    res[v], _ = evaluate(P, v)
for v, r in res.items():
    json.dump(r, open(os.path.join(OUTD, f'natgrp_{LAB}_{v}.json'), 'w'), indent=1)
    print(f'== {LAB} {v}: juv_ll {r["juv_ll"]:.3f} adult_ll {r["adult_ll"]:.3f} | native_leave_ad {r["leave"]["native_ad"]:.4f} '
          f'native_depart_ad {r["leave"]["native_depart_ad"]:.4f}', flush=True)
    for age in ('juv', 'adult'):
        for k, q in r[age].items():
            q0 = res['map'][age][k]
            print(f'   {LAB} {v:5s} {age:5s} {k:16s} n {q["n"]:4d} obs {q["obs_away"]:.3f} pred {q["pred_away"]:.3f} ll {q["ll"]:9.3f}'
                  f' (d vs map {q["ll"] - q0["ll"]:+8.3f}; away {q["ll_away"] - q0["ll_away"]:+8.3f}, own {q["ll_own"] - q0["ll_own"]:+8.3f})', flush=True)
