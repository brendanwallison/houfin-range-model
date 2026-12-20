"""hops_cand2.py (12-08, editor request item 2): EXACT sink-to-sink hops in the ancestry of 2025 breeders (CAND2 best fit;
provisional). Same frozen, teacher-forced linear tag step as geo_cand2.py (contribution_budget_pnk.lineage_replay machinery).
Tags = hop level h = 0, 1, 2, 3+ of the WHOLE population from the end of year t0 (all birds start at h = 0). Each year, birds
that DEPART a habitat-sink cell (era-mean potential growth < 1 in the era containing that year) and arrive anywhere (dispersal
arrivals, adults and juveniles, after journey survival and settlement) move up one level; stayers, and every bird leaving a
non-sink cell, keep their level; newborns inherit their breeders' level mix. So h counts moves out of habitat-sink cells along
the ancestry: h >= 1 = the lineage passed through (bred or was raised in, then left) at least one habitat-sink cell since t0.
(Arrivals of birds that leave and land back in their own cell count as a departure; small.)
CHECK: the levels sum to the fitted Na[T] (cell-relative, occupied cells); no negative tags.
Output: MASSFX_CAND2/hops/MAP_hops_T2025_t<t0>.npy (4, N land) + hops_check.json; summary hops_summary.json/.md by destination
class (occupied by the 11-17 rule, 2010-25: habitat sinks, strong sources) x region (GP / ETF / West / ALL)."""
import json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from core import jnp, af
import jax
import contribution_budget_pnk as CB

OUT = Path('/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/hops'); OUT.mkdir(parents=True, exist_ok=True)
Cc_ = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache'
t00 = time.time(); log = lambda *s: print(f'[hops {time.time() - t00:.0f}s]', *s, flush=True)
M = core.Model(); P = core.load_params(core.MAP_PARAMS); R = M.run(P, audit=False); x, states = R['x'], R['states']
ctx = CB.pp_context(af, x, states)
lr, lc, land, zero, qc = ctx['lr'], ctx['lc'], ctx['land'], ctx['zero'], ctx['qc']; has_res = ctx['res'] is not None
na, nj = jnp.asarray(states[1]), jnp.asarray(states[2])
ia, ij = CB._init_pools(x)
prev_a = jnp.concatenate((ia[None], na[:-1])); prev_j = jnp.concatenate((ij[None], nj[:-1]))
prev_R = jnp.concatenate(((x['adult_resident'] * ia)[None], (jnp.asarray(states[3]) * na)[:-1])) if has_res else None
yb = x.get('yearling_breeding', False); assert yb
yrs = np.asarray(M.years).astype(int); yi = {int(y): i for i, y in enumerate(yrs)}
m = np.load(f'{Cc_}/MAP.npz', allow_pickle=True); meta = np.load(f'{Cc_}/meta.npz', allow_pickle=True)
assert np.array_equal(meta['rows'], np.asarray(lr)) and np.array_equal(meta['cols'], np.asarray(lc))
ERAS = ['1902_1950', '1951_1965', '1966_1993', '1994_2009', '2010_2025']
sinkyear = np.zeros((len(yrs),) + tuple(land.shape))
for e in ERAS:
    lo, hi = int(e[:4]), int(e[5:]); s = np.zeros(land.shape); s[np.asarray(lr), np.asarray(lc)] = (m[f'lampot_{e}'] < 1)
    sinkyear[(yrs >= lo) & (yrs <= hi)] = s
SY = jnp.asarray(sinkyear); H = 4


def sdiv(u, v):
    ok = v > 1e-300
    return jnp.where(ok, jnp.clip(u / jnp.where(ok, v, 1.), 0., 1.), 0.)


def step(carry, t):
    Ia, Ij = carry                                                       # (H, Ny, Nx)
    a_ = prev_a[t]; j_ = prev_j[t]; Rr = prev_R[t] if has_res else None
    sa, sj, f, k, c, move, _, cs, _ = CB.pp_setup(af, x, ctx, t, a_, j_, Rr)
    s = SY[t]
    with CB.floor_free(af):
        Iap = [None] * H; Ijs = [None] * H; Ija = [None] * H
        up_a = [jnp.zeros_like(s)] * (H + 1); up_ja = [jnp.zeros_like(s)] * (H + 1)
        for h in range(H):
            apn, jsn, jan = move(Ia[h] * (1 - s), Ij[h] * (1 - s))
            aps, jss, jas, (_, aas) = move(Ia[h] * s, Ij[h] * s, pieces=True)
            Iap[h] = apn + (aps - aas); Ijs[h] = jsn + jss; Ija[h] = jan
            hn = min(h + 1, H - 1); up_a[hn] = up_a[hn] + aas; up_ja[hn] = up_ja[hn] + jas
        Iap = jnp.stack([Iap[h] + up_a[h] for h in range(H)]); Ijs = jnp.stack(Ijs); Ija = jnp.stack([Ija[h] + up_ja[h] for h in range(H)])
    ap, js, ja = move(a_, j_)
    sa, sj, dm = CB._pp_disease(x, ctx, t, sa, sj, ap, js, ja)
    new = af.reproduction_age_structured(ap, js, ja * dm, sa, sj, f, k, c, x['allee_gamma'], allee_relative=x.get('allee_relative', False),
                                         yearling_breeding=yb, veit=x.get('veit_reproduction', False), c_s=cs)
    if cs is not None:
        sa = sa / (1. + cs * af.crowding_argument((ap + js + ja * dm) / jnp.maximum(k, 1e-12)))
    Ian = Iap * sa[None] + Ijs * sj[None] + Ija * dm[None]
    an, jn = jnp.maximum(new[0] * land, 0.), jnp.maximum(new[1] * land, 0.)
    qb = sdiv(Ian, new[0][None])
    Ian = jnp.minimum(jnp.maximum(Ian * land[None], 0.), an[None]); Ijn = jnp.minimum(qb * jn[None], jn[None])
    if x.get('process_noise') is not None:
        mult = jnp.exp(zero.at[lr, lc].set(x['process_noise'][t])); Ian, Ijn = Ian * mult[None], Ijn * mult[None]; an, jn = an * mult, jn * mult
    if qc is not None:
        fq = CB.quasi_extinction_factor(an + jn, qc); Ian, Ijn = Ian * fq[None], Ijn * fq[None]
    return (Ian, Ijn), Ian[:, lr, lc]


chk = {}; T = 2025
for t0y in (2015, 2005):
    t0 = yi[t0y]; steps = yi[T] - t0
    I0 = (jnp.zeros((H,) + land.shape).at[0].set(na[t0]), jnp.zeros((H,) + land.shape).at[0].set(nj[t0]))
    _, o = jax.jit(lambda: jax.lax.scan(step, I0, t0 + 1 + jnp.arange(steps)))()
    o = np.asarray(jax.block_until_ready(o))[-1]                         # (H, NL) at end of 2025
    Nt = np.asarray(na)[yi[T]][np.asarray(lr), np.asarray(lc)]; mm = Nt >= 1e-4 * Nt.max()
    chk[f't{t0y}'] = dict(sum_vs_fitted_maxabs_rel=float(np.abs(o.sum(0) - Nt).max() / Nt.max()),
                         sum_vs_fitted_cellrel_occ=float((np.abs(o.sum(0) - Nt)[mm] / Nt[mm]).max()), min=float(o.min()))
    np.save(OUT / f'MAP_hops_T{T}_t{t0y}.npy', (o / np.where(Nt > 0, Nt, 1.)[None]).astype(np.float32))
    log(t0y, json.dumps(chk[f't{t0y}']))
(OUT / 'hops_check.json').write_text(json.dumps(chk, indent=1))
# ---- summary
ty = (yrs >= 2010) & (yrs <= 2025); occ = (m['mated'][ty].astype(np.float32) >= .5).mean(0) >= .5
Cc = np.nan_to_num(m['C_2010_2025'], nan=-1.); lp = m['lampot_2010_2025']; N = m['den_2010_2025'].astype(np.float64); l1 = meta['l1']
REG = {'GP': l1 == 9, 'ETF': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13]), 'ALL': np.ones_like(occ)}
DEST = {'habitat_sink': occ & (lp < 1), 'strong_sink': occ & (Cc < .95), 'strong_source': occ & (Cc > 1.05)}
summ = {}; md = ['# Exact sink-to-sink hops in the ancestry of 2025 breeders (CAND2 best fit; provisional)', '',
                 'h = number of departures from habitat-sink cells along the ancestry since t0; breeder-weighted over occupied destination cells.', '',
                 '| lag | destination | region | cells | share h >= 1 | share h >= 2 | share h = 3+ | mean h (3+ counted as 3) |', '|---|---|---|---|---|---|---|---|']
for t0y in (2015, 2005):
    A = np.load(OUT / f'MAP_hops_T{T}_t{t0y}.npy').astype(np.float64); lag = T - t0y
    for cn, dm_ in DEST.items():
        for g, gm in REG.items():
            k = dm_ & gm
            if not k.any():
                continue
            w = N[k]; Ak = A[:, k]
            r = dict(cells=int(k.sum()), ge1=float((Ak[1:].sum(0) * w).sum() / w.sum()), ge2=float((Ak[2:].sum(0) * w).sum() / w.sum()),
                     h3=float((Ak[3] * w).sum() / w.sum()), mean=float(((Ak * np.arange(H)[:, None]).sum(0) * w).sum() / w.sum()))
            summ[f'lag{lag}_{cn}_{g}'] = r
            md.append(f"| {lag} | {cn} | {g} | {r['cells']} | {r['ge1']:.2f} | {r['ge2']:.2f} | {r['h3']:.2f} | {r['mean']:.2f} |")
json.dump(summ, open(OUT / 'hops_summary.json', 'w'), indent=1); open(OUT / 'hops_summary.md', 'w').write('\n'.join(md) + '\n')
print('\n'.join(md)); log('HOPSDONE')
