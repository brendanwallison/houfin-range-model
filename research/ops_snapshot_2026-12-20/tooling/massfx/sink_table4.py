"""sink_table.py (12-09, editor Task 1 for the user's source-sink redirection): one table, three denominators, every class.
Classes per era (occupied cells only; occupied = mated fraction >= .5 in >= half the era's years (user rule, 12-09 fix); sensitivity: era-mean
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
from scipy.optimize import brentq
import contribution_budget_pnk as CB

OUT = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2'; C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache'; EXT = 40
t00 = time.time(); log = lambda *s: print(f'[st {time.time() - t00:.0f}s]', *s, flush=True)
M = core.Model(); P = core.load_params(core.MAP_PARAMS); R = M.run(P, audit=False); x, states = R['x'], R['states']
ctx = CB.pp_context(af, x, states)
lr, lc, land, zero, qc = ctx['lr'], ctx['lc'], ctx['land'], ctx['zero'], ctx['qc']; has_res = ctx['res'] is not None
yb = x.get('yearling_breeding', False); T = int(x['time']); yrs = np.asarray(M.years).astype(int)
m = np.load(f'{C}/MAP.npz', allow_pickle=True); meta = np.load(f'{C}/meta.npz', allow_pickle=True)
l1 = np.asarray(meta['l1']); l2 = np.asarray(meta['l2']); L2 = json.loads(str(meta['l2meta']))
gam = float(np.asarray(x['allee_gamma'])); mf = lambda N: np.asarray(af.allee_mated_fraction(jnp.asarray(gam * np.asarray(N, float))))
n50 = brentq(lambda N: float(mf(N)) - .5, 1e-9, 1.)  # TRUE n50 of the runtime form (k=3, per capita); ln2/gamma was 1.22x too high
from src.model import age_fields as AFD; KMIN = float(AFD._FLOOR); log('n50', n50, 'Kmin', KMIN, 'Kmin/n50', KMIN / n50, 'mated(Kmin)', float(mf(KMIN)))
NGRID = n50 * np.logspace(-2, 3, 61)
REG = {'Great Plains': l1 == 9, 'Eastern Temperate Forests': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13]), 'All': np.ones_like(l1, bool)}
ERAS = [(1902, 1950), (1966, 1993), (1994, 2009), (2010, 2025)]
NA = np.asarray(states[1])[:, np.asarray(lr), np.asarray(lc)]
import occ_rule; _MF = np.asarray(af.allee_mated_fraction(jnp.asarray(gam * NA)))   # 12-09 user occupancy rule (CONSIDERATIONS 'Source-sink reach' 11-17)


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


def gmax_closed(y1):
    """max over N of one-year closed growth (a'+j')/(a+j) at y1 conditions, a:j at the cell's reference ratio, no noise."""
    s1 = int(np.searchsorted(yrs, y1)); na, nj = np.asarray(states[1])[s1], np.asarray(states[2])[s1]
    tot = na + nj; wa = np.where(tot > 0, na / np.maximum(tot, 1e-300), 1.); wj = 1. - wa
    Rf = (np.asarray(states[3])[s1]) if has_res else None

    @jax.jit
    def g1(N):
        a = jnp.asarray(wa) * N * land; j = jnp.asarray(wj) * N * land
        sa, sj, f, k, c, move, diag, cs, _ = CB.pp_setup(af, x, ctx, s1, a, j, (jnp.asarray(Rf) * a) if has_res else None)
        sa, sj, dm = CB._pp_disease(x, ctx, s1, sa, sj, a, j, 0. * j)
        new = af.reproduction_age_structured(a, j, 0. * j, sa, sj, f, k, c, x['allee_gamma'], allee_relative=x.get('allee_relative', False),
                                             yearling_breeding=yb, veit=x.get('veit_reproduction', False), c_s=cs)
        return ((new[0] + new[1]) / jnp.maximum(a + j, 1e-300))[lr, lc]
    G = np.stack([np.asarray(g1(float(N))) for N in NGRID]); return G.max(0), NGRID[G.argmax(0)]


rows, l2rows, cls_save, allee_rows = [], [], {}, []
for y0, y1 in ERAS:
    e = f'{y0}_{y1}'; tt = (yrs >= y0) & (yrs <= y1)
    den = np.asarray(m[f'den_{e}'], float); Cc = np.nan_to_num(np.asarray(m[f'C_{e}'], float), nan=-1.); lp = np.asarray(m[f'lampot_{e}'], float)
    floors = {'mated': occ_rule.occupied(_MF, tt), 'n50': NA[tt].mean(0) >= n50}   # 12-09 user rule (occ_rule.py); 'n50' = era-mean sensitivity
    viable_sink = (lp >= 1) & (Cc < 1); viable_occ = floors['mated'] & (lp >= 1)
    end0 = closed_persist(viable_occ, y0, y1)  # v2 design: closed from the ERA START (cells empty then never fill)
    st0 = NA[int(np.searchsorted(yrs, y0)) - 1]; f0 = viable_occ & (end0 < n50)
    log(e, 'era-start design: fails', int(f0.sum()), 'of which below n50 at era start', int((f0 & (st0 < n50)).sum()))
    end = closed_persist(viable_occ, y1, y1); persists = end >= n50  # v3: closed from the era's FINAL-year state, EXT yr at final-year conditions
    Gm, Nst = gmax_closed(y1); pred_fail = Gm < 1
    conf = {'pred_fail&fails': int((viable_occ & pred_fail & ~persists).sum()), 'pred_fail&persists': int((viable_occ & pred_fail & persists).sum()),
            'pred_persist&fails': int((viable_occ & ~pred_fail & ~persists).sum()), 'pred_persist&persists': int((viable_occ & ~pred_fail & persists).sum())}
    edge = 1. / float(mf(KMIN)); band = {}
    for nm, ed in (('Kmin', edge), ('20n50', 1. / float(mf(20 * n50))), ('40n50', 1. / float(mf(40 * n50)))):
        b = (lp >= 1) & (lp < ed)
        band[nm] = dict(edge=ed, **{r: dict(land=int((b & rm).sum()), of_land=float((b & rm).sum() / rm.sum()), occupied=int((b & rm & floors['mated']).sum()),
                     of_occupied=float((b & rm & floors['mated']).sum() / max((rm & floors['mated']).sum(), 1)),
                     of_breeders=float(den[b & rm & floors['mated']].sum() / max(den[rm & floors['mated']].sum(), 1e-300))) for r, rm in REG.items()})
    bandK = (lp >= 1) & (lp < edge)
    conf_band = {'band&fails': int((viable_occ & bandK & ~persists).sum()), 'band&persists': int((viable_occ & bandK & persists).sum()),
                 'outside&fails': int((viable_occ & ~bandK & ~persists).sum()), 'outside&persists': int((viable_occ & ~bandK & persists).sum())}
    fails_sink = viable_occ & ~persists
    allee_rows.append(dict(era=e, n_viable_occ=int(viable_occ.sum()), n_fail=int(fails_sink.sum()), n_fail_Clt1=int((fails_sink & (Cc < 1)).sum()),
                           n_fail_Cge1=int((fails_sink & (Cc >= 1)).sum()), confusion_Gmax=conf, confusion_lp_band=conf_band, band=band,
                           fail_cells=dict(lp=lp[fails_sink].round(4).tolist(), Gmax=Gm[fails_sink].round(4).tolist(), C=Cc[fails_sink].round(3).tolist(),
                                           l1=l1[fails_sink].tolist(), end_over_n50=(end[fails_sink] / n50).round(3).tolist(),
                                           Nstar_over_n50=(Nst[fails_sink] / n50).round(2).tolist()),
                           Gmax_viable_quantiles=np.quantile(Gm[viable_occ], [0, .01, .05, .5]).round(4).tolist(),
                           end_hist=np.histogram(np.log10(np.maximum(end[viable_occ], 1e-30) / n50), bins=[-31, -6, -3, -1, 0, 1, 2, 5])[0].tolist()))
    log(e, 'confusion Gmax', conf, 'band', conf_band)
    for fl, occ in floors.items():
        K = {'habitat sink': occ & (lp < 1), 'pseudo-sink': occ & viable_sink & persists, 'mate-limited true sink': occ & viable_sink & ~persists,
             'source': occ & (lp >= 1) & (Cc >= 1)}
        if fl == 'mated':
            cls_save[e] = {k: v for k, v in K.items()}
        for r, rm in REG.items():
            o = occ & rm; W = den[o].sum()
            row = dict(era=e, floor=fl, region=r, land_cells=int(rm.sum()), occupied_cells=int(o.sum()), occupied_share_of_land=float(o.sum() / rm.sum()))
            for k, v in K.items():
                s = v & rm
                row[k] = dict(cells=int(s.sum()), of_land=float(s.sum() / rm.sum()), of_occupied=float(s.sum() / max(o.sum(), 1)), of_breeders=float(den[s].sum() / max(W, 1e-300)))
            rows.append(row)
    log(e, 'closed test', int((floors['mated'] & viable_sink).sum()), 'viable sinks,', int((floors['mated'] & viable_sink & persists).sum()), 'persist; fails total (all viable)', int(fails_sink.sum()))
# Level II, 2010-25, mated rule
e = '2010_2025'; den = np.asarray(m[f'den_{e}'], float); occ = occ_rule.occupied(_MF, (yrs >= 2010) & (yrs <= 2025))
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
mated_tab = {f'{mm:.3f}': float(mf(mm * n50)) for mm in (1, 2, 2.9, 2.9 * np.log(2.) / gam / n50, 5, 10, KMIN / n50, 20, 40)}
json.dump(dict(rows=rows, level2_2010_2025=l2rows, n50=n50, n50_old_wrong=np.log(2.) / gam, Kmin=KMIN, mated=mated_tab, allee=allee_rows), open(f'{OUT}/sink_table_v4.json', 'w'), indent=1)
np.savez_compressed(f'{OUT}/sink_table_classes_v4.npz', **{f'{e}|{k}': v for e, d in cls_save.items() for k, v in d.items()})
log('STDONE')
