"""pseudo_sink.py (12-09, ledger 700): are viable-habitat sinks pseudo-sinks (Watkinson & Sutherland 1995) or true sinks?
Frozen CAND2_F replay (export_cut.py machinery, contribution_budget_pnk.pp_setup per year; nonlinear: departure, crowding, settlement
and journey survival recomputed from the replayed state).
  (a) net immigration per breeder 2010-2025: immigrants = arrivals settling in a cell from OTHER cells (adult post-dispersal + juvenile
      arrivals, minus the cell's own stayers and self-returners a*diag_a, j*diag_j); emigrants = mass the cell's birds deliver to other
      cells (per-origin delivered totals from one VJP of the linear movement step at ones, minus the self part); both over the cell's
      start-of-year breeders a; breeder-weighted (sum / sum) by CEC Level I.
  (b) import cut from 2010: in each TARGET cell only its own stayers and self-returners stay; its emigrants still land elsewhere;
      every other cell as fitted. Run to 2025, then EXT more years at 2025 conditions without process noise, for the reference (no cut)
      and the cut; targets = viable-habitat sinks (occupied, era potential growth >= 1, C < 1) or habitat sinks (potential growth < 1).
usage: run.sh pseudo_sink.py   -> MASSFX_CAND2/pseudo_sink.json, pseudo_sink_<variant>.npz"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from core import jnp, af
import jax
import contribution_budget_pnk as CB

OUT = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2'; C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache'
START, EXT = 2010, int(os.environ.get('PS_EXT', '40'))
t00 = time.time(); log = lambda *s: print(f'[ps {time.time() - t00:.0f}s]', *s, flush=True)
M = core.Model(); P = core.load_params(core.MAP_PARAMS); R = M.run(P, audit=False); x, states = R['x'], R['states']
ctx = CB.pp_context(af, x, states)
lr, lc, land, zero, qc = ctx['lr'], ctx['lc'], ctx['land'], ctx['zero'], ctx['qc']; has_res = ctx['res'] is not None
yb = x.get('yearling_breeding', False); T = int(x['time'])
yrs = np.asarray(M.years).astype(int); start = int(np.searchsorted(yrs, START))
m = np.load(f'{C}/MAP.npz', allow_pickle=True); meta = np.load(f'{C}/meta.npz', allow_pickle=True)
assert np.array_equal(meta['rows'], np.asarray(lr)) and np.array_equal(meta['cols'], np.asarray(lc))
e = '2010_2025'; ty = (yrs >= 2010) & (yrs <= 2025)
occ = (m['mated'][ty].astype(np.float32) >= .5).mean(0) >= .5; Cc = np.nan_to_num(m[f'C_{e}'], nan=-1.); lp = m[f'lampot_{e}']
SETS = {'viable_sink': occ & (lp >= 1) & (Cc < 1), 'habitat_sink': occ & (lp < 1)}
l1 = np.asarray(meta['l1']); REG = {'Great Plains': l1 == 9, 'Eastern Temperate Forests': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13]), 'All': np.ones_like(l1, bool)}
gam = float(np.asarray(x['allee_gamma']))


def replay(tmask, ext=EXT):
    Tg = zero.at[lr, lc].set(jnp.asarray(tmask, jnp.float64)); keep = 1. - Tg

    def step(carry, t):
        a, j, Rr = carry
        te = jnp.minimum(t, T - 1)
        sa, sj, f, k, c, move, diag, cs, _ = CB.pp_setup(af, x, ctx, te, a, j, Rr if has_res else None)
        ap, js, ja = move(a, j)
        ap = keep * ap + Tg * (a * diag[0]); ja = keep * ja + Tg * (j * diag[2])     # import cut in target cells (no-op if none)
        sa, sj, dm = CB._pp_disease(x, ctx, te, sa, sj, ap, js, ja)
        new = af.reproduction_age_structured(ap, js, ja * dm, sa, sj, f, k, c, x['allee_gamma'], allee_relative=x.get('allee_relative', False),
                                             yearling_breeding=yb, veit=x.get('veit_reproduction', False), c_s=cs)
        fr = CB._res_update(x, Rr, ap, new[0], js, sj, ja * dm) if has_res else None
        pn = 1. if x.get('process_noise') is None else jnp.where(t < T, jnp.exp(zero.at[lr, lc].set(x['process_noise'][te])), 1.)
        new = tuple(jnp.maximum(v * land, 0.) * pn for v in new)
        if qc is not None:
            fq = CB.quasi_extinction_factor(new[0] + new[1], qc); new = tuple(v * fq for v in new)
        Rn = (fr * new[0]) if has_res else Rr
        return (new[0], new[1], Rn), new[0][lr, lc]
    na, nj = jnp.asarray(states[1]), jnp.asarray(states[2])
    R0 = (jnp.asarray(states[3])[start - 1] * na[start - 1]) if has_res else zero
    _, out = jax.jit(lambda: jax.lax.scan(step, (na[start - 1], nj[start - 1], R0), jnp.arange(start, T + ext)))()
    return np.asarray(jax.block_until_ready(out))                        # (T - start + ext, NL) breeders for next season


@jax.jit
def flows(t, a, j, Rr):
    """immigrant and emigrant mass per cell at the fitted state of year t (no cut)."""
    sa, sj, f, k, c, move, diag, cs, _ = CB.pp_setup(af, x, ctx, t, a, j, Rr if has_res else None)
    ap, js, ja = move(a, j)
    imm = (ap - a * diag[0]) + (ja - j * diag[2])
    tot = lambda aa, jj: sum(jnp.sum(v) for v in move(aa, jj))
    _, vjp = jax.vjp(tot, jnp.ones_like(a), jnp.ones_like(j)); ga, gj = vjp(1.)
    emi = a * (ga - diag[0]) + j * (gj - diag[1] - diag[2])
    return imm[lr, lc], emi[lr, lc]


res = dict(start=START, ext=EXT, sets={k: int(v.sum()) for k, v in SETS.items()})
# (a) flows at the fitted states, 2010-2025
na, nj = jnp.asarray(states[1]), jnp.asarray(states[2]); RR = jnp.asarray(states[3]) * na if has_res else None
IM = []; EM = []; A = []
for t in range(start, T):
    i_, e_ = flows(t, na[t - 1], nj[t - 1], RR[t - 1] if has_res else zero)
    IM.append(np.asarray(i_)); EM.append(np.asarray(e_)); A.append(np.asarray(na[t - 1])[np.asarray(lr), np.asarray(lc)])
IM, EM, A = np.stack(IM), np.stack(EM), np.stack(A)
res['net_imm_per_breeder'] = {s: {r: dict(immigrants=float(IM[:, mk & rm].sum() / A[:, mk & rm].sum()), emigrants=float(EM[:, mk & rm].sum() / A[:, mk & rm].sum()),
                                          net=float((IM - EM)[:, mk & rm].sum() / A[:, mk & rm].sum()), cells=int((mk & rm).sum()))
                                  for r, rm in REG.items() if (mk & rm).sum() > 0}
                              for s, mk in list(SETS.items()) + [('source', occ & (Cc >= 1))]}
log('flows', json.dumps(res['net_imm_per_breeder']))
# (b) replays
ref = replay(np.zeros_like(occ)); fitted = np.asarray(states[1])[start:, np.asarray(lr), np.asarray(lc)]
res['ref_vs_fitted_maxabs_rel'] = float(np.abs(ref[:T - start] - fitted).max() / fitted.max())
n50 = np.log(2.) / gam
yy = np.arange(START, T + EXT - start + START)
for s, mk in SETS.items():
    cut = replay(mk); np.savez_compressed(f'{OUT}/pseudo_sink_{s}.npz', cut=cut.astype(np.float32), ref=ref.astype(np.float32), target=mk, years=yy)
    out = {}
    for r, rm in REG.items():
        sel = mk & rm
        if sel.sum() == 0:
            continue
        rc, cc = ref[:, sel].sum(1), cut[:, sel].sum(1)
        i25 = 2025 - START; iend = len(yy) - 1
        out[r] = dict(cells=int(sel.sum()), ratio_2025=float(cc[i25] / rc[i25]), ratio_end=float(cc[iend] / rc[iend]),
                      ratio_end_minus10=float(cc[iend - 10] / rc[iend - 10]),
                      cut_change_last10yr=float(cc[iend] / cc[iend - 10] - 1.), ref_change_last10yr=float(rc[iend] / rc[iend - 10] - 1.),
                      occupied_share_2025_ref=float(np.mean(ref[i25, sel] >= n50)), occupied_share_2025_cut=float(np.mean(cut[i25, sel] >= n50)),
                      occupied_share_end_ref=float(np.mean(ref[iend, sel] >= n50)), occupied_share_end_cut=float(np.mean(cut[iend, sel] >= n50)))
    res[s] = out; log(s, json.dumps(out))
json.dump(res, open(f'{OUT}/pseudo_sink.json', 'w'), indent=1); log('PSDONE')
