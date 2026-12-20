"""sink_table.py (12-09, editor Task 1 for the user's source-sink redirection): one table, three denominators, every class.
Classes per era (occupied cells only; occupied = era-mean breeders >= 1e-4 x the densest cell = ED Table 2 floor; sensitivity: era-mean
density >= n50):
  habitat sink (true sink)  era potential growth < 1 (all persist only with immigrants: ledger 702)
  pseudo-sink               potential growth >= 1, C < 1, persists CLOSED (no immigration, no emigration) 40 yr at the era's final-year conditions
  mate-limited true sink    potential growth >= 1, C < 1, fails closed (density < n50 at the end; ledger 703 mechanism)
  source                    potential growth >= 1, C >= 1   (the 50-cell top-left quadrant, potential growth < 1 & C >= 1, counts as habitat sink)
Denominators: all land cells, occupied cells, breeders (era-mean). Rows: L1 (GP, ETF, West, all) x era; plus Level II for 2010-25.
Closed replays: CAND2_F frozen replay (contribution_budget_pnk.pp_setup), target = that era's viable C < 1 cells, from the era's start."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from core import jnp, af
import jax
import contribution_budget_pnk as CB

OUT = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2'; C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache'; EXT = 40
t00 = time.time(); log = lambda *s: print(f'[st {time.time() - t00:.0f}s]', *s, flush=True)
M = core.Model(); P = core.load_params(core.MAP_PARAMS); R = M.run(P, audit=False); x, states = R['x'], R['states']
ctx = CB.pp_context(af, x, states)
lr, lc, land, zero, qc = ctx['lr'], ctx['lc'], ctx['land'], ctx['zero'], ctx['qc']; has_res = ctx['res'] is not None
yb = x.get('yearling_breeding', False); T = int(x['time']); yrs = np.asarray(M.years).astype(int)
m = np.load(f'{C}/MAP.npz', allow_pickle=True); meta = np.load(f'{C}/meta.npz', allow_pickle=True)
l1 = np.asarray(meta['l1']); l2 = np.asarray(meta['l2']); L2 = json.loads(str(meta['l2meta']))
gam = float(np.asarray(x['allee_gamma'])); n50 = np.log(2.) / gam
REG = {'Great Plains': l1 == 9, 'Eastern Temperate Forests': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13]), 'All': np.ones_like(l1, bool)}
ERAS = [(1902, 1950), (1966, 1993), (1994, 2009), (2010, 2025)]
NA = np.asarray(states[1])[:, np.asarray(lr), np.asarray(lc)]


def closed_persist(tmask, y0, y1):
    """closed replay of the target cells from y0, run to y1 then EXT years at y1 conditions (no process noise after y1); density at the end."""
    s0, s1 = int(np.searchsorted(yrs, y0)), int(np.searchsorted(yrs, y1))
    Tg = zero.at[lr, lc].set(jnp.asarray(tmask, jnp.float64)); keep = 1. - Tg

    def step(carry, t):
        a, j, Rr = carry
        te = jnp.minimum(t, s1)
        sa, sj, f, k, c, move, diag, cs, _ = CB.pp_setup(af, x, ctx, te, a, j, Rr if has_res else None)
        ap, js, ja = move(a * keep, j * keep)
        ap = keep * ap + Tg * a; js = keep * js + Tg * j; ja = keep * ja
        sa, sj, dm = CB._pp_disease(x, ctx, te, sa, sj, ap, js, ja)
        new = af.reproduction_age_structured(ap, js, ja * dm, sa, sj, f, k, c, x['allee_gamma'], allee_relative=x.get('allee_relative', False),
                                             yearling_breeding=yb, veit=x.get('veit_reproduction', False), c_s=cs)
        fr = CB._res_update(x, Rr, ap, new[0], js, sj, ja * dm) if has_res else None
        pn = 1. if x.get('process_noise') is None else jnp.where(t <= s1, jnp.exp(zero.at[lr, lc].set(x['process_noise'][te])), 1.)
        new = tuple(jnp.maximum(v * land, 0.) * pn for v in new)
        if qc is not None:
            fq = CB.quasi_extinction_factor(new[0] + new[1], qc); new = tuple(v * fq for v in new)
        Rn = (fr * new[0]) if has_res else Rr
        return (new[0], new[1], Rn), None
    na, nj = jnp.asarray(states[1]), jnp.asarray(states[2])
    R0 = (jnp.asarray(states[3])[s0 - 1] * na[s0 - 1]) if has_res else zero
    (aE, _, _), _ = jax.jit(lambda: jax.lax.scan(step, (na[s0 - 1], nj[s0 - 1], R0), jnp.arange(s0, s1 + 1 + EXT)))()
    return np.asarray(aE)[np.asarray(lr), np.asarray(lc)]


rows, l2rows, cls_save = [], [], {}
for y0, y1 in ERAS:
    e = f'{y0}_{y1}'; tt = (yrs >= y0) & (yrs <= y1)
    den = np.asarray(m[f'den_{e}'], float); Cc = np.nan_to_num(np.asarray(m[f'C_{e}'], float), nan=-1.); lp = np.asarray(m[f'lampot_{e}'], float)
    floors = {'1e-4': den >= 1e-4 * den.max(), 'n50': NA[tt].mean(0) >= n50}
    viable_sink = (lp >= 1) & (Cc < 1)
    end = closed_persist(floors['1e-4'] & viable_sink, y0, y1); persists = end >= n50
    for fl, occ in floors.items():
        K = {'habitat sink': occ & (lp < 1), 'pseudo-sink': occ & viable_sink & persists, 'mate-limited true sink': occ & viable_sink & ~persists,
             'source': occ & (lp >= 1) & (Cc >= 1)}
        if fl == '1e-4':
            cls_save[e] = {k: v for k, v in K.items()}
        for r, rm in REG.items():
            o = occ & rm; W = den[o].sum()
            row = dict(era=e, floor=fl, region=r, land_cells=int(rm.sum()), occupied_cells=int(o.sum()), occupied_share_of_land=float(o.sum() / rm.sum()))
            for k, v in K.items():
                s = v & rm
                row[k] = dict(cells=int(s.sum()), of_land=float(s.sum() / rm.sum()), of_occupied=float(s.sum() / max(o.sum(), 1)), of_breeders=float(den[s].sum() / max(W, 1e-300)))
            rows.append(row)
    log(e, 'closed test', int((floors['1e-4'] & viable_sink).sum()), 'viable sinks,', int((floors['1e-4'] & viable_sink & persists).sum()), 'persist')
# Level II, 2010-25, 1e-4 floor
e = '2010_2025'; den = np.asarray(m[f'den_{e}'], float); occ = den >= 1e-4 * den.max()
for k2 in sorted(set(l2[occ].tolist())):
    if str(int(k2)) not in L2:
        continue
    rm = l2 == k2; o = occ & rm; W = den[o].sum()
    if den[o].sum() / den[occ].sum() < .005:
        continue
    row = dict(code=L2[str(int(k2))].get('code'), name=L2[str(int(k2))].get('name', ''), land_cells=int(rm.sum()), occupied_cells=int(o.sum()), share_of_all_breeders=float(W / den[occ].sum()))
    for k, v in cls_save[e].items():
        s = v & rm
        row[k] = dict(cells=int(s.sum()), of_land=float(s.sum() / rm.sum()), of_occupied=float(s.sum() / max(o.sum(), 1)), of_breeders=float(den[s].sum() / max(W, 1e-300)))
    l2rows.append(row)
json.dump(dict(rows=rows, level2_2010_2025=l2rows, n50=n50), open(f'{OUT}/sink_table.json', 'w'), indent=1)
np.savez_compressed(f'{OUT}/sink_table_classes.npz', **{f'{e}|{k}': v for e, d in cls_save.items() for k, v in d.items()})
log('STDONE')
