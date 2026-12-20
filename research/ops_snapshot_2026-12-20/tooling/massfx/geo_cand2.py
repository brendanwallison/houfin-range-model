"""geo_cand2.py (12-08): exact geographic ANCESTRY decomposition for the CAND2 forward (port of postpk/geo_pk.py, 11-17, to
contribution_budget_pnk.lineage_replay: per-piece settlement, native/introduced kernels, resident adults, adult journeys).
With the fitted run's per-year setup frozen (teacher-forced like lineage_replay: departure, crowding, settlement, journey
survival, mate finding, disease and quasi-extinction decided on the fitted TOTAL; tags move with the same floor-free linear
move, survive like the cell's birds, newborns inherit the breeder share) the tag update is linear. Tag k = the whole
end-of-year-t0 population (adults + juveniles) of land cell c0 + k; propagated to each destination year T, the tags give
A[i, j] = share of cell j's end-of-year-T adults (= breeders of year T + 1) descended from cell i's end-of-year-t0 population.
CHECK: all chunks' tags sum to the fitted Na[T] (cell-relative, occupied cells); no negative tags.
usage (finalfig_cand2/run.sh): geo_cand2.py --pairs T:t0[,T:t0...] [--chunk K] [--limit-chunks n] [--params P.npz] [--tag NAME]
Writes MASSFX_CAND2/geo/<tag>_A_T<T>_t<t0>.npy (float32, origin x destination over land cells) + <tag>_check.json."""
import argparse, functools, json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from core import jnp, af
import jax
import contribution_budget_pnk as CB

p = argparse.ArgumentParser()
p.add_argument('--pairs', required=True); p.add_argument('--chunk', type=int, default=32); p.add_argument('--limit-chunks', type=int, default=0)
p.add_argument('--params', default=None); p.add_argument('--tag', default='MAP')
a = p.parse_args()
OUT = Path('/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/geo'); OUT.mkdir(parents=True, exist_ok=True)
t00 = time.time()
M = core.Model(); P = core.load_params(a.params or core.MAP_PARAMS)
R = M.run(P, audit=False); x, states = R['x'], R['states']
ctx = CB.pp_context(af, x, states)
lr, lc, land, zero, qc = ctx['lr'], ctx['lc'], ctx['land'], ctx['zero'], ctx['qc']; has_res = ctx['res'] is not None
na, nj = jnp.asarray(states[1]), jnp.asarray(states[2])
ia, ij = CB._init_pools(x)
prev_a = jnp.concatenate((ia[None], na[:-1])); prev_j = jnp.concatenate((ij[None], nj[:-1]))
prev_R = jnp.concatenate(((x['adult_resident'] * ia)[None], (jnp.asarray(states[3]) * na)[:-1])) if has_res else None
yb = x.get('yearling_breeding', False); assert yb
yrs = np.asarray(M.years).astype(int); yi = {int(y): i for i, y in enumerate(yrs)}
NL = len(np.asarray(lr)); K = a.chunk
PAIRS = [tuple(int(u) for u in v.split(':')) for v in a.pairs.split(',')]
log = lambda *s: print(f'[geo {time.time() - t00:.0f}s]', *s, flush=True)
# release pulse must not fall inside a tagged window (pulse birds carry no origin tag)
pk = np.arange(len(yrs)) - int(np.asarray(x['inv_timestep'])); ipop = np.asarray(x['inv_pop'])
pulse_years = [int(yrs[t]) for t in range(len(yrs)) if 0 <= pk[t] < ipop.shape[1] and np.abs(ipop[:, pk[t]]).max() > 0]


def sdiv(u, v):
    ok = v > 1e-300
    return jnp.where(ok, jnp.clip(u / jnp.where(ok, v, 1.), 0., 1.), 0.)


def step(carry, t):
    Ia, Ij = carry                                                       # (K, Ny, Nx)
    a_ = prev_a[t]; j_ = prev_j[t]; Rr = prev_R[t] if has_res else None
    sa, sj, f, k, c, move, _, cs, _ = CB.pp_setup(af, x, ctx, t, a_, j_, Rr)
    with CB.floor_free(af):
        Iap, Ijs, Ija = jax.vmap(lambda u, v: move(u, v))(Ia, Ij)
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


@functools.partial(jax.jit, static_argnums=(2,))
def run_chunk(c0, t0, tmax_steps):
    idx = c0 + jnp.arange(K); ok = (idx < NL).astype(jnp.float64); idc = jnp.minimum(idx, NL - 1)
    oh = jnp.zeros((K,) + land.shape).at[jnp.arange(K), lr[idc], lc[idc]].set(ok)
    I0 = (oh * na[t0][None], oh * nj[t0][None])
    _, out = jax.lax.scan(step, I0, t0 + 1 + jnp.arange(tmax_steps))
    return out                                                           # (steps, K, NL): tags' end-of-year adults at t0+1 ..


chk = dict(pulse_years=pulse_years, pairs=PAIRS, K=K)
for t0y in sorted({q[1] for q in PAIRS}):
    Ts = sorted(T for T, t0 in PAIRS if t0 == t0y and T > t0y)
    assert not any(t0y < py <= max(Ts) for py in pulse_years), ('release pulse inside the tagged window', t0y)
    t0 = yi[t0y]; steps = yi[max(Ts)] - t0
    nch = (NL + K - 1) // K
    if a.limit_chunks:
        nch = min(nch, a.limit_chunks)
    Afull = {T: np.zeros((NL, NL), np.float64) for T in Ts}; ts = time.time()
    for ci in range(nch):
        o = np.asarray(run_chunk(jnp.asarray(ci * K), jnp.asarray(t0), steps))
        n = min(K, NL - ci * K)
        for T in Ts:
            Afull[T][ci * K:ci * K + n] = o[yi[T] - t0 - 1, :n]
        log(f't0 {t0y} chunk {ci + 1}/{nch}', f'{time.time() - ts:.0f}s')
    for T in Ts:
        Nt = np.asarray(na)[yi[T]][np.asarray(lr), np.asarray(lc)]
        S = Afull[T].sum(0); occ = Nt > 1e-12 * Nt.max()
        if not a.limit_chunks:
            m = Nt >= 1e-4 * Nt.max()
            chk[f'sum_vs_fitted_maxabs_rel_T{T}_t{t0y}'] = float(np.abs(S - Nt).max() / Nt.max())
            chk[f'sum_vs_fitted_cellrel_occ_T{T}_t{t0y}'] = float((np.abs(S - Nt)[m] / Nt[m]).max())
        chk[f'min_T{T}_t{t0y}'] = float(Afull[T].min())
        A = np.where(occ[None], Afull[T] / np.where(occ, Nt, 1.)[None], 0.)
        np.save(OUT / f'{a.tag}_A_T{T}_t{t0y}.npy', A.astype(np.float32))
    chk[f'sec_t{t0y}'] = round(time.time() - ts, 1); chk[f'chunks_t{t0y}'] = nch
    log('PAIRDONE', t0y, json.dumps({k: v for k, v in chk.items() if f'_t{t0y}' in k}))
chk['total_s'] = round(time.time() - t00, 1)
(OUT / f'{a.tag}_check.json').write_text(json.dumps(chk, indent=1)); log('GEODONE', json.dumps(chk)[:1500])
