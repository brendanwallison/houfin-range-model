"""export_cut.py (12-08): source export-cut counterfactual for CAND2 (CONSIDERATIONS 2026-11-17: "the export-cut counterfactual
remains the test of whether sources structure the range"). Attribution (geo_cand2.py) says where sink birds descend from; this
asks whether sinks DEPEND on source exports.
Replay (nonlinear, = contribution_budget_pnk.isolation_replay: each year's departure / crowding / settlement / journey survival
recomputed from the replayed state) from START (default 2010) to 2025, in which birds LEAVING source cells are removed each year:
a source cell keeps its adult and juvenile stayers; its departing birds (including those whose journey would end in their own
cell) are lost; non-source cells move as usual. Source set = occupied (mated fraction >= .5 in >= half the 2010-25 years) cells
with Runge C above a threshold in 2010-25 (strong: C > 1.05; all: C >= 1). Reference = the same replay with no cut (checks the
replay against the fitted run).
Outputs per variant: breeders by cell and year; for sink cells (occupied, potential growth < 1, or C < .95), the 2025 breeder ratio
cut / reference and occupancy loss (mated fraction rule at the replay's density: density >= n50) against distance to the nearest
source; MASSFX_CAND2/export_cut_<variant>.npz + export_cut.json."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from core import jnp, af
import jax
import contribution_budget_pnk as CB

OUT = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2'; C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache'
START = int(os.environ.get('EC_START', '2010'))
t00 = time.time(); log = lambda *s: print(f'[ec {time.time() - t00:.0f}s]', *s, flush=True)
M = core.Model(); P = core.load_params(core.MAP_PARAMS); R = M.run(P, audit=False); x, states = R['x'], R['states']
ctx = CB.pp_context(af, x, states)
lr, lc, land, zero, qc = ctx['lr'], ctx['lc'], ctx['land'], ctx['zero'], ctx['qc']; has_res = ctx['res'] is not None
yb = x.get('yearling_breeding', False)
yrs = np.asarray(M.years).astype(int); start = int(np.searchsorted(yrs, START))
m = np.load(f'{C}/MAP.npz', allow_pickle=True); meta = np.load(f'{C}/meta.npz', allow_pickle=True)
assert np.array_equal(meta['rows'], np.asarray(lr)) and np.array_equal(meta['cols'], np.asarray(lc))
e = '2010_2025'; ty = (yrs >= 2010) & (yrs <= 2025)
occ = (m['mated'][ty].astype(np.float32) >= .5).mean(0) >= .5; Cc = np.nan_to_num(m[f'C_{e}'], nan=-1.); lp = m[f'lampot_{e}']
VARS = {'none': np.zeros_like(occ), 'strong': occ & (Cc > 1.05), 'all': occ & (Cc >= 1)}


def replay(srcmask):
    S = zero.at[lr, lc].set(jnp.asarray(srcmask, jnp.float64)); keep = 1. - S

    def step(carry, t):
        a, j, Rr = carry
        sa, sj, f, k, c, move, _, cs, _ = CB.pp_setup(af, x, ctx, t, a, j, Rr if has_res else None)
        apn, jsn, jan = move(a * keep, j * keep)                        # non-source birds move as fitted
        aps, jss, _, (_, aas) = move(a * S, j * S, pieces=True)          # source birds: keep stayers only
        ap = apn + (aps - aas) * S; js = jsn + jss * S; ja = jan
        sa, sj, dm = CB._pp_disease(x, ctx, t, sa, sj, ap, js, ja)
        new = af.reproduction_age_structured(ap, js, ja * dm, sa, sj, f, k, c, x['allee_gamma'], allee_relative=x.get('allee_relative', False),
                                             yearling_breeding=yb, veit=x.get('veit_reproduction', False), c_s=cs)
        fr = CB._res_update(x, Rr, ap, new[0], js, sj, ja * dm) if has_res else None
        mult = 1. if x.get('process_noise') is None else jnp.exp(zero.at[lr, lc].set(x['process_noise'][t]))
        new = tuple(jnp.maximum(v * land, 0.) * mult for v in new)
        if qc is not None:
            fq = CB.quasi_extinction_factor(new[0] + new[1], qc); new = tuple(v * fq for v in new)
        Rn = (fr * new[0]) if has_res else Rr
        return (new[0], new[1], Rn), new[0][lr, lc]
    na, nj = jnp.asarray(states[1]), jnp.asarray(states[2])
    R0 = (jnp.asarray(states[3])[start - 1] * na[start - 1]) if has_res else zero
    _, out = jax.jit(lambda: jax.lax.scan(step, (na[start - 1], nj[start - 1], R0), jnp.arange(start, x['time'])))()
    return np.asarray(jax.block_until_ready(out))                        # (T - start, NL) breeders for next season


res = {}; fitted = np.asarray(states[1])[start:, np.asarray(lr), np.asarray(lc)]
for v, mask in VARS.items():
    o = replay(mask); np.savez_compressed(f'{OUT}/export_cut_{v}.npz', Na=o.astype(np.float32), src=mask)
    res[v] = dict(src_cells=int(mask.sum()), replay_vs_fitted_maxabs_rel=float(np.abs(o - fitted).max() / fitted.max()) if v == 'none' else None)
    log(v, json.dumps(res[v]))
json.dump(dict(start=START, variants=res), open(f'{OUT}/export_cut.json', 'w'), indent=1); log('ECDONE')
