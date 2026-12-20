"""tail_tests.py (ledger 707 + 709 pre-regs, 12-09): tail vs mean dispersal, CAND2_F MAP, CPU replays, no refit.
usage: tail_tests.py PART  with PART in ident | t1 | t2 | t5 | t3 | t4
Kernels are rebuilt from their unit-mass real-space MASTER exactly as age_priors builds them (fine juvenile pieces =
fine memberships x master; juvenile edges = fine_edges(edges(coarse memberships x master)); adult = master, edges(master)),
for the introduced and native sets. Distances: cell-centre offsets x 54 km (wrapped FFT layout), D in units of each kernel's
OWN measured grid mean (own cell included).
  CUT  : master x 1[d <= D], edges kept from the fitted kernel -> mass beyond D lost (movers die); all cells move with it.
  FOLD : master x 1[d <= D] / within-D mass, rebuilt with its own edges -> same movers, unit mass, shorter distances.
  EXP / GAUSS (t2): radially symmetric exp(-d/b) / exp(-d^2/2s^2) at cell centres, scale bisected so the grid mean equals the
         fitted kernel's grid mean; pieces, journey survival Q per piece, departure and settlement unchanged.
Replays: from the fitted 2009-end state through 2010-2025 (fitted process noise), then EXT yr at 2025 conditions (no noise)."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from core import jnp, af
import jax
import contribution_budget_pnk as CB
from src.model import age_priors as AP
from scipy.optimize import brentq

PART = sys.argv[1]
OUT = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2'; C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache'
CELL = 54.0; EXT = 40; START = 2010
t00 = time.time(); log = lambda *s: print(f'[tt {time.time() - t00:.0f}s]', *s, flush=True)
M = core.Model(); P = core.load_params(core.MAP_PARAMS); R = M.run(P, audit=False); x, states = R['x'], R['states']
ctx0 = CB.pp_context(af, x, states)
lr, lc, land, zero, qc = ctx0['lr'], ctx0['lc'], ctx0['land'], ctx0['zero'], ctx0['qc']; has_res = ctx0['res'] is not None
LR, LC = np.asarray(lr), np.asarray(lc)
yb = x.get('yearling_breeding', False); T = int(x['time']); yrs = np.asarray(M.years).astype(int)
start = int(np.searchsorted(yrs, START)); s25 = T - 1
gam = float(np.asarray(x['allee_gamma'])); mf = lambda N: np.asarray(af.allee_mated_fraction(jnp.asarray(gam * np.asarray(N, float))))
n50 = brentq(lambda N: float(mf(N)) - .5, 1e-9, 1.)
meta = np.load(f'{C}/meta.npz', allow_pickle=True); l1 = np.asarray(meta['l1']); lon = np.asarray(meta['lon']); lat = np.asarray(meta['lat'])
m = np.load(f'{C}/MAP.npz', allow_pickle=True)
REG = {'GP': l1 == 9, 'ETF': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13]), 'All': np.ones_like(l1, bool)}
cls = np.load(f'{OUT}/sink_table_classes_v4.npz')
E25 = '2010_2025'
CLS = {'true sink': cls[f'{E25}|habitat sink'], 'pseudo-sink': cls[f'{E25}|pseudo-sink'], 'fails closed': cls[f'{E25}|mate-limited true sink'],
       'source': cls[f'{E25}|source']}

# ---------------------------------------------------------------- kernel masters and builder
Ly, Lx = np.asarray(x['juvenile_fft_kernel_stack']).shape[-2:]
iy = np.minimum(np.arange(Ly), Ly - np.arange(Ly)); ix = np.minimum(np.arange(Lx), Lx - np.arange(Lx))
DKM = CELL * np.sqrt(iy[:, None] ** 2 + ix[None, :] ** 2)
memb = np.asarray(AP._LKT['memb'], np.float64); memb_o = np.asarray(AP._LKT['memb_orig'], np.float64); FP = AP.FINE_PARENT
land_f = np.fft.fft2(np.asarray(AP._LKT['land_pad'], np.float64)); lm = np.asarray(x['land_mask']) > .5; Ny, Nx = lm.shape


def edges(k):
    kn = k / k.sum(axis=(-2, -1), keepdims=True)
    e = np.real(np.fft.ifft2(land_f * np.conj(np.fft.fft2(kn))))[..., :Ny, :Nx]
    return np.where(lm, np.maximum(e, 1e-12), 1.)


def build_juv(ms):
    jr = memb * ms[None]; jr12 = memb_o * ms[None]
    je = np.asarray(AP.fine_edges(jnp.asarray(edges(jr12)), jnp.asarray(jr12[:, 0, 0]), FP))
    return np.fft.fft2(jr), je


def build_ad(ms):
    return np.fft.fft2(ms), edges(ms[None])[0]


real = lambda F: np.real(np.fft.ifft2(np.asarray(F)))
MS = {'juv_i': real(x['juvenile_fft_kernel_stack']).sum(0), 'ad_i': real(x['adult_fft_kernel'])}
nk = list(x['native_kernels']); MS['juv_n'] = real(nk[1]).sum(0); MS['ad_n'] = real(nk[3])
MEAN = {k: float((v * DKM).sum() / v.sum()) for k, v in MS.items()}
OWN = {k: float(v[0, 0] / v.sum()) for k, v in MS.items()}
FIT = {'juv_i': (np.asarray(x['juvenile_fft_kernel_stack']), np.asarray(x['juvenile_edge_correction_stack'])),
       'ad_i': (np.asarray(x['adult_fft_kernel']), np.asarray(x['adult_edge_correction'])),
       'juv_n': (np.asarray(nk[1]), np.asarray(nk[2])), 'ad_n': (np.asarray(nk[3]), np.asarray(nk[4]))}


def kernel_set(spec):
    """spec: kind -> (mode, arg); mode in full | cut(D) | fold(D) | master(array) | band((dmin, dmax)) | zero. Returns x copy."""
    out = {}
    for k in ('juv_i', 'ad_i', 'juv_n', 'ad_n'):
        mode, arg = spec.get(k, ('full', None)); ms = MS[k]; Ff, Ef = FIT[k]
        if mode == 'full':
            out[k] = (Ff, Ef); continue
        if mode in ('cut', 'band', 'zero'):
            keep = (DKM <= arg + 1e-6) if mode == 'cut' else ((DKM > arg[0] + 1e-6) & (DKM <= arg[1] + 1e-6)) if mode == 'band' else np.zeros_like(DKM, bool)
            if k.startswith('juv'):
                out[k] = (np.fft.fft2(real(Ff) * keep[None]), Ef)        # per piece (memberships fixed) -> same as master x keep
            else:
                out[k] = (np.fft.fft2(real(Ff) * keep), Ef)
            continue
        if mode == 'fold':
            keep = DKM <= arg + 1e-6; nm = ms * keep; nm = nm / nm.sum()
        elif mode == 'master':
            nm = arg
        out[k] = build_juv(nm) if k.startswith('juv') else build_ad(nm)
    xm = dict(x)
    xm['juvenile_fft_kernel_stack'], xm['juvenile_edge_correction_stack'] = (jnp.asarray(out['juv_i'][0]), jnp.asarray(out['juv_i'][1]))
    xm['adult_fft_kernel'], xm['adult_edge_correction'] = jnp.asarray(out['ad_i'][0]), jnp.asarray(out['ad_i'][1])
    n2 = list(nk); n2[1], n2[2], n2[3], n2[4] = (jnp.asarray(out['juv_n'][0]), jnp.asarray(out['juv_n'][1]), jnp.asarray(out['ad_n'][0]),
                                                  jnp.asarray(out['ad_n'][1]))
    xm['native_kernels'] = tuple(n2)
    return xm


def by_mult(mode, mult):
    return {k: (mode, mult * MEAN[k]) for k in MS}


# ---------------------------------------------------------------- replay
na_f, nj_f = jnp.asarray(states[1]), jnp.asarray(states[2])
FIT_A = np.asarray(states[1])[:, LR, LC]


def replay(xm, block=None, closed=None, t_from=None, n_after=EXT):
    """adults per year (start .. s25 + n_after) on land. block: (S mask over land, 'stay'|'die'): birds in S cells do not depart
    ('stay') or their departers die ('die'); arrivals INTO S cells unchanged. closed: land mask of cells that neither send nor
    receive (closed replay), started at t_from."""
    ctxm = CB.pp_context(af, xm, states)
    s0 = start if t_from is None else t_from
    S = zero if block is None else zero.at[lr, lc].set(jnp.asarray(block[0], jnp.float64)); keep = 1. - S
    Tg = zero if closed is None else zero.at[lr, lc].set(jnp.asarray(closed, jnp.float64)); kc = 1. - Tg
    bmode = None if block is None else block[1]

    def step(carry, t):
        a, j, Rr = carry
        te = jnp.minimum(t, s25)
        sa, sj, f, k, c, move, _, cs, _ = CB.pp_setup(af, xm, ctxm, te, a, j, Rr if has_res else None)
        if closed is not None:
            ap, js, ja = move(a * kc, j * kc); ap = kc * ap + Tg * a; js = kc * js + Tg * j; ja = kc * ja
        elif bmode is None:
            ap, js, ja = move(a, j)
        else:
            ap, js, ja = move(a * keep, j * keep)
            if bmode == 'stay':
                ap = ap + S * a; js = js + S * j
            else:
                aps, jss, _, (_, aarr) = move(a * S, j * S, pieces=True)
                ap = ap + (aps - aarr); js = js + jss
        sa, sj, dm = CB._pp_disease(x, ctxm, te, sa, sj, ap, js, ja)
        new = af.reproduction_age_structured(ap, js, ja * dm, sa, sj, f, k, c, x['allee_gamma'], allee_relative=x.get('allee_relative', False),
                                             yearling_breeding=yb, veit=x.get('veit_reproduction', False), c_s=cs)
        fr = CB._res_update(x, Rr, ap, new[0], js, sj, ja * dm) if has_res else None
        pn = 1. if x.get('process_noise') is None else jnp.where(t <= s25, jnp.exp(zero.at[lr, lc].set(x['process_noise'][te])), 1.)
        new = tuple(jnp.maximum(v * land, 0.) * pn for v in new)
        if qc is not None:
            fq = CB.quasi_extinction_factor(new[0] + new[1], qc); new = tuple(v * fq for v in new)
        Rn = (fr * new[0]) if has_res else Rr
        return (new[0], new[1], Rn), new[0][lr, lc]
    R0 = (jnp.asarray(states[3])[s0 - 1] * na_f[s0 - 1]) if has_res else zero
    _, out = jax.jit(lambda: jax.lax.scan(step, (na_f[s0 - 1], nj_f[s0 - 1], R0), jnp.arange(s0, s25 + 1 + n_after)))()
    return np.asarray(jax.block_until_ready(out))


def occ_sets(A, ref):
    """occupied at 2025 and +EXT under the 1e-4 floor (of the reference run's max at that time) and the n50 floor."""
    o = {}
    for tag, i in (('2025', s25 - start), ('plus40', -1)):
        o[tag] = {'1e-4': A[i] >= 1e-4 * ref[i].max(), 'n50': A[i] >= n50}
    return o


def summarise(A, ref, name):
    oa, orf = occ_sets(A, ref), occ_sets(ref, ref); res = dict(name=name)
    for tag in ('2025', 'plus40'):
        i = s25 - start if tag == '2025' else -1
        for fl in ('1e-4', 'n50'):
            occ, occr = oa[tag][fl], orf[tag][fl]; d = {}
            for rn, rm in REG.items():
                dd = dict(total_occupied=int((occ & rm).sum()), total_occupied_ref=int((occr & rm).sum()))
                for cn, cm in CLS.items():
                    s = cm & rm
                    dd[cn] = dict(cells=int(s.sum()), kept=int((occ & s).sum()), kept_ref=int((occr & s).sum()),
                                  kept_share=float((occ & s).sum() / max(s.sum(), 1)), kept_share_of_ref=float((occ & s).sum() / max((occr & s).sum(), 1)),
                                  kept_of_land=float((occ & s).sum() / rm.sum()),
                                  breeders_vs_ref=float(A[i][s].sum() / max(ref[i][s].sum(), 1e-300)))
                d[rn] = dd
            res[f'{tag}|{fl}'] = d
    return res


def brief(r, tag='2025|1e-4'):
    d = r[tag]
    return {rn: (d[rn]['true sink']['kept'], d[rn]['true sink']['cells'], round(d[rn]['true sink']['breeders_vs_ref'], 3),
                 d[rn]['pseudo-sink']['kept'], d[rn]['source']['kept'], d[rn]['total_occupied'] - d[rn]['total_occupied_ref']) for rn in REG}


if PART == 'ident':
    ok = {}
    for k in MS:
        Ff, Ef = FIT[k]
        Fb, Eb = build_juv(MS[k]) if k.startswith('juv') else build_ad(MS[k])
        ok[k] = dict(mean_km=MEAN[k], own_cell=OWN[k], fft_rel=float(np.abs(Fb - Ff).max() / np.abs(Ff).max()),
                     edge_absmax=float(np.abs(Eb - Ef)[..., lm].max()), master_mass=float(MS[k].sum()), memb_sum_dev=float(np.abs(memb.sum(0) - 1).max()))
    log('builder identity', ok)
    ref = replay(x); fit = FIT_A[start:]
    e1 = float(np.abs(ref[:s25 - start + 1] - fit).max() / fit.max())
    xf = kernel_set({k: ('full', None) for k in MS}); r2 = replay(xf); e2 = float(np.abs(r2 - ref).max() / ref.max())
    xc = kernel_set(by_mult('cut', 1e6)); r3 = replay(xc); e3 = float(np.abs(r3 - ref).max() / ref.max())
    xo = kernel_set(by_mult('fold', 1e6)); r4 = replay(xo); e4 = float(np.abs(r4 - ref).max() / ref.max())
    log('replay vs fitted 2010-25 rel', e1, 'kernel_set(full)', e2, 'CUT inf', e3, 'FOLD inf (rebuilt)', e4)
    np.save(f'{OUT}/tail_ref_adults.npy', ref)
    json.dump(dict(kernels=ok, replay_vs_fitted_rel=e1, full_set_rel=e2, cut_inf_rel=e3, fold_inf_rebuilt_rel=e4, n50=n50, start=START, ext=EXT,
                   ref_summary=summarise(ref, ref, 'reference')), open(f'{OUT}/tail_ident.json', 'w'), indent=1)
    log('IDENTDONE')

if PART in ('t1', 't2', 't5'):
    ref = np.load(f'{OUT}/tail_ref_adults.npy')

if PART == 't1':
    res = dict(means_km=MEAN, own_cell=OWN, variants={})
    for mode in ('cut', 'fold'):
        for mult in (.5, 1., 1.5, 2., 3., 5.):
            A = replay(kernel_set(by_mult(mode, mult))); r = summarise(A, ref, f'{mode}_{mult}')
            r['beyond_D_mass'] = {k: float(MS[k][DKM > mult * MEAN[k] + 1e-6].sum()) for k in MS}
            res['variants'][f'{mode}_{mult}'] = r
            np.save(f'{OUT}/tail_t1_{mode}_{mult}.npy', A[[s25 - start, -1]])
            log(mode, mult, 'true sinks kept / cells, breeders vs ref, pseudo kept, sources kept, d occupied', brief(r), '+40', brief(r, 'plus40|1e-4'))
            json.dump(res, open(f'{OUT}/tail_t1_v4.json', 'w'), indent=1)
    log('T1DONE')

if PART == 't2':
    def matched(k, shape):
        f = (lambda s: np.exp(-DKM / s)) if shape == 'exp' else (lambda s: np.exp(-.5 * (DKM / s) ** 2))
        g = lambda s: (f(s) * DKM).sum() / f(s).sum() - MEAN[k]
        s = brentq(g, 10., 5000.); ms = f(s); ms = ms / ms.sum()
        return ms, s
    res = dict(means_km=MEAN, variants={})
    for shape in ('exp', 'gauss'):
        spec = {}; info = {}
        for k in MS:
            ms, s = matched(k, shape); spec[k] = ('master', ms)
            info[k] = dict(scale_km=s, grid_mean=float((ms * DKM).sum()), own_cell=float(ms[0, 0]), own_cell_fitted=OWN[k],
                           beyond_2x=float(ms[DKM > 2 * MEAN[k]].sum()), beyond_2x_fitted=float(MS[k][DKM > 2 * MEAN[k]].sum()),
                           beyond_3x=float(ms[DKM > 3 * MEAN[k]].sum()), beyond_3x_fitted=float(MS[k][DKM > 3 * MEAN[k]].sum()),
                           leaver_mean=float((ms * DKM)[DKM > 0].sum() / ms[DKM > 0].sum()),
                           leaver_mean_fitted=float((MS[k] * DKM)[DKM > 0].sum() / MS[k][DKM > 0].sum()))
        A = replay(kernel_set(spec)); r = summarise(A, ref, shape); r['kernels'] = info
        res['variants'][shape] = r; np.save(f'{OUT}/tail_t2_{shape}.npy', A[[s25 - start, -1]])
        log(shape, info, brief(r), '+40', brief(r, 'plus40|1e-4'))
    # own-cell-matched variant: same grid mean AND same own-cell share (the rest of the shape exp / gauss over d > 0)
    for shape in ('exp', 'gauss'):
        spec = {}; info = {}
        for k in MS:
            f = (lambda s: np.exp(-DKM / s)) if shape == 'exp' else (lambda s: np.exp(-.5 * (DKM / s) ** 2))
            off = DKM > 0; tgt = MEAN[k] / (1. - OWN[k])          # mean over leavers so the all-bird mean is matched
            g = lambda s: (f(s) * DKM)[off].sum() / f(s)[off].sum() - tgt
            s = brentq(g, 10., 5000.); ms = np.where(off, f(s), 0.); ms = ms / ms.sum() * (1. - OWN[k]); ms[0, 0] = OWN[k]
            spec[k] = ('master', ms)
            info[k] = dict(scale_km=s, grid_mean=float((ms * DKM).sum()), own_cell=float(ms[0, 0]), beyond_2x=float(ms[DKM > 2 * MEAN[k]].sum()),
                           beyond_2x_fitted=float(MS[k][DKM > 2 * MEAN[k]].sum()), beyond_3x=float(ms[DKM > 3 * MEAN[k]].sum()),
                           beyond_3x_fitted=float(MS[k][DKM > 3 * MEAN[k]].sum()))
        A = replay(kernel_set(spec)); r = summarise(A, ref, shape + '_ownmatched'); r['kernels'] = info
        res['variants'][shape + '_ownmatched'] = r; np.save(f'{OUT}/tail_t2_{shape}_own.npy', A[[s25 - start, -1]])
        log(shape, 'own-matched', info, brief(r), '+40', brief(r, 'plus40|1e-4'))
        json.dump(res, open(f'{OUT}/tail_t2_v4.json', 'w'), indent=1)
    log('T2DONE')

if PART == 't5':
    S = CLS['true sink'] | CLS['pseudo-sink'] | CLS['fails closed']
    K25 = np.asarray(x['K_flat'])[s25]
    ps = CLS['pseudo-sink']
    # closed reference density of every pseudo-sink: closed from the fitted 2025 state, EXT yr at 2025 conditions
    Ac = replay(x, closed=ps, t_from=s25 + 1, n_after=EXT - 1); Nc = Ac[-1]
    log('closed pseudo-sinks: end/2025 median', float(np.median(Nc[ps] / FIT_A[s25][ps])))
    res = dict(block_set_cells=int(S.sum()), arms={})
    xfold = kernel_set(by_mult('fold', 2.))
    for tail, xm in (('full', x), ('fold2', xfold)):
        for relay in ('on', 'stay', 'die'):
            A = ref if (tail == 'full' and relay == 'on') else replay(xm, block=None if relay == 'on' else (S, relay))
            r = summarise(A, ref, f'{tail}|{relay}')
            for tag, i in (('2025', s25 - start), ('plus40', -1)):
                el = {}
                for rn, rm in REG.items():
                    s = ps & rm; N = A[i][s]
                    if s.sum() == 0:
                        continue
                    el[rn] = dict(N_over_Nclosed_bw=float((N * N / Nc[s]).sum() / N.sum()), sumN_over_sumNclosed=float(N.sum() / Nc[s].sum()),
                                  N_over_K_bw=float((N * N / K25[s]).sum() / N.sum()), sumN_over_sumK=float(N.sum() / K25[s].sum()))
                r[f'elevation_{tag}'] = el
            res['arms'][f'{tail}|{relay}'] = r
            log(tail, relay, brief(r), '+40', brief(r, 'plus40|1e-4'), 'elev GP', r['elevation_2025'].get('GP'))
            json.dump(res, open(f'{OUT}/tail_t5_v4.json', 'w'), indent=1)
    log('T5DONE')

# ---------------------------------------------------------------- flows (t3, t4): settling immigrants by origin distance / class
INF = 1e9
FLOW_SPECS = {'imm': {k: ('band', (0., INF)) for k in MS},
              'gt1': {k: ('band', (MEAN[k], INF)) for k in MS},
              'gt2': {k: ('band', (2 * MEAN[k], INF)) for k in MS},
              'nat_imm': {'juv_i': ('zero', None), 'ad_i': ('zero', None), 'juv_n': ('band', (0., INF)), 'ad_n': ('band', (0., INF))},
              'nat_gt2': {'juv_i': ('zero', None), 'ad_i': ('zero', None), 'juv_n': ('band', (2 * MEAN['juv_n'], INF)), 'ad_n': ('band', (2 * MEAN['ad_n'], INF))}}


def flows(spec_names, origins, years):
    """sum over years of settling immigrants (juvenile arrivals after journey survival + adult arrivals) per destination land
    cell, for each spec x origin mask; fitted states. Also yearly departure probabilities pa, pj (kernel-independent)."""
    Og = jnp.stack([zero.at[lr, lc].set(jnp.asarray(o, jnp.float64)) for o in origins])
    out = {}; pa_y = pj_y = None
    for sn in spec_names:
        xm = kernel_set(FLOW_SPECS[sn]); ctxm = CB.pp_context(af, xm, states)

        @jax.jit
        def one(t):
            a, j = na_f[t - 1], nj_f[t - 1]; Rr = (jnp.asarray(states[3])[t - 1] * a) if has_res else None
            _, _, _, _, _, move, _, _, pr = CB.pp_setup(af, xm, ctxm, t, a, j, Rr)
            def arr(O):
                _, _, ja, (_, aarr) = move(a * O, j * O, pieces=True)
                return (ja + aarr)[lr, lc]
            return jax.vmap(arr)(Og), pr['pa'][lr, lc], pr['pj'][lr, lc]
        acc = {y: None for y in years}; pa_l, pj_l = [], []
        for y in years:
            t = int(np.searchsorted(yrs, y)); f, pa, pj = one(t); acc[y] = np.asarray(f); pa_l.append(np.asarray(pa)); pj_l.append(np.asarray(pj))
        out[sn] = np.stack([acc[y] for y in years])          # (years, origins, land)
        pa_y, pj_y = np.stack(pa_l), np.stack(pj_l)
        log('flows', sn, 'done')
    return out, pa_y, pj_y


xy = np.stack([np.asarray(meta['rows'], float), np.asarray(meta['cols'], float)], 1) * CELL


def nearest_km(src_mask, dst_mask):
    if not src_mask.any():
        return np.full(dst_mask.sum(), np.nan), np.zeros(dst_mask.sum(), int)
    A, B = xy[dst_mask], xy[src_mask]
    dd = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)); i = dd.argmin(1)
    return dd[np.arange(len(A)), i], np.flatnonzero(src_mask)[i]


def q(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return dict(n=int(v.size), median=float(np.median(v)) if v.size else None, p10=float(np.quantile(v, .1)) if v.size else None,
                p90=float(np.quantile(v, .9)) if v.size else None)


if PART == 't3':
    den = np.asarray(m[f'den_{E25}'], float); Cc = np.nan_to_num(np.asarray(m[f'C_{E25}'], float), nan=-1.); lp = np.asarray(m[f'lampot_{E25}'], float)
    occ = CLS['true sink'] | CLS['pseudo-sink'] | CLS['fails closed'] | CLS['source']
    core_ = occ & (den >= np.quantile(den[occ], .9)) & (Cc > 1)
    ORG = {'core source': core_, 'other source': CLS['source'] & ~core_, 'pseudo-sink': (CLS['pseudo-sink'] | CLS['fails closed']) & ~core_,
           'true sink': (lp < 1) & ~core_}
    ORG['other'] = ~(ORG['core source'] | ORG['other source'] | ORG['pseudo-sink'] | ORG['true sink'])
    names = list(ORG); yrs_ = list(range(2010, 2026))
    F, pa, pj = flows(['imm', 'gt1', 'gt2'], [ORG[n] for n in names], yrs_)
    S = {k: v.sum(0) for k, v in F.items()}                       # (origins, land)
    tot = S['imm'].sum(0)
    np.savez_compressed(f'{OUT}/tail_t3_flows.npz', **{k: v.astype(np.float32) for k, v in S.items()}, origins=np.array(names))
    res = dict(origins={n: int(v.sum()) for n, v in ORG.items()}, core_rule='occupied 2010-25, era-mean density >= 90th pct of occupied, C > 1', groups={})
    for gname, gm in (('true sink', CLS['true sink']), ('pseudo-sink', CLS['pseudo-sink'])):
        for rn, rm in REG.items():
            s = gm & rm & (tot > 0)
            if s.sum() == 0:
                continue
            sh = {'beyond_1x': S['gt1'].sum(0)[s] / tot[s], 'beyond_2x': S['gt2'].sum(0)[s] / tot[s]}
            for i, n in enumerate(names):
                sh[f'from_{n}'] = S['imm'][i][s] / tot[s]
            sh['core_beyond_2x'] = S['gt2'][0][s] / tot[s]
            w = den[s]
            d = dict(cells=int(s.sum()), imm_per_breeder_median=float(np.median(tot[s] / np.maximum(den[s], 1e-300))))
            for k, v in sh.items():
                d[k] = dict(cell_median=float(np.median(v)), breeder_weighted=float((v * w).sum() / w.sum()))
            terc = np.quantile(den[s], [1 / 3, 2 / 3]); tb = np.digitize(den[s], terc)
            d['by_density_tercile'] = {f'T{b + 1}': dict(den_median_over_n50=float(np.median(den[s][tb == b]) / n50),
                                                         beyond_2x=float(np.median(sh['beyond_2x'][tb == b])), beyond_1x=float(np.median(sh['beyond_1x'][tb == b])),
                                                         from_core=float(np.median(sh['from_core source'][tb == b]))) for b in range(3)}
            from scipy.stats import spearmanr
            d['spearman_density_vs_beyond2x'] = float(spearmanr(den[s], sh['beyond_2x'])[0])
            d['spearman_density_vs_core'] = float(spearmanr(den[s], sh['from_core source'])[0])
            res['groups'][f'{gname}|{rn}'] = d
            log(gname, rn, {k: (round(v['cell_median'], 3), round(v['breeder_weighted'], 3)) for k, v in d.items() if isinstance(v, dict) and 'cell_median' in v},
                d['by_density_tercile'], 'rho', round(d['spearman_density_vs_beyond2x'], 2), round(d['spearman_density_vs_core'], 2))
    json.dump(res, open(f'{OUT}/tail_t3.json', 'w'), indent=1); log('T3DONE')

if PART == 't4':
    lam = np.asarray(R['lam']); NA = np.asarray(R['Na']); years_all = [int(y) for y in yrs]
    F, pa, pj = flows(['imm', 'gt2', 'nat_imm', 'nat_gt2'], [np.ones(len(LR), bool)], years_all)
    Fy = {k: v[:, 0] for k, v in F.items()}                         # (years, land)
    np.savez_compressed(f'{OUT}/tail_t4_flows.npz', **{k: v.astype(np.float32) for k, v in Fy.items()}, pa=pa.astype(np.float32), pj=pj.astype(np.float32))
    RG = {'GP': l1 == 9, 'GP west of 99W': (l1 == 9) & (lon < -99), 'GP east of 99W': (l1 == 9) & (lon >= -99), 'West': REG['West'], 'ETF': REG['ETF']}
    dec = []
    for d0 in range(1900, 2030, 10):
        tt = (yrs >= d0) & (yrs <= d0 + 9)
        lp = lam[tt].mean(0); den = NA[tt].mean(0); occ = den >= 1e-4 * den.max(); vi = lp >= 1
        core_ = occ & vi & (den >= np.quantile(den[occ], .9))
        imm = Fy['imm'][tt].sum(0); g2 = Fy['gt2'][tt].sum(0)
        row = dict(decade=d0)
        for rn, rm in RG.items():
            ts = occ & (lp < 1) & rm
            dk, _ = nearest_km(core_, ts)
            sh2 = g2[ts] / np.maximum(imm[ts], 1e-300)
            row[rn] = dict(land=int(rm.sum()), viable_share=float(vi[rm].mean()), occupied_share=float(occ[rm].mean()),
                           true_sink_share_of_occupied=float(ts.sum() / max((occ & rm).sum(), 1)), occ_true_sinks=int(ts.sum()),
                           dist_to_core_km=q(dk), beyond_2x_share=q(sh2[imm[ts] > 0]))
        dec.append(row)
        log(d0, {rn: (round(v['viable_share'], 2), round(v['occupied_share'], 2), round(v['true_sink_share_of_occupied'], 2),
                      v['dist_to_core_km']['median'] and round(v['dist_to_core_km']['median']), v['beyond_2x_share']['median'] and round(v['beyond_2x_share']['median'], 3))
                 for rn, v in row.items() if rn != 'decade'})
    # edges: native western edge (1902-50, GP) vs introduced eastern (ETF 1966-93, 2010-25) and Plains (GP 1966-93, 2010-25) edges
    iota = np.asarray(ctx0['iota'])[LR, LC]
    edges_out = {}
    for name, (y0, y1, rm, lineage) in {'native GP edge 1902-1950': (1902, 1950, l1 == 9, 'native'),
                                        'native West edge 1902-1950': (1902, 1950, REG['West'], 'native'),
                                        'introduced ETF edge 1966-1993': (1966, 1993, REG['ETF'], 'introduced'),
                                        'introduced GP edge 1966-1993': (1966, 1993, l1 == 9, 'introduced'),
                                        'introduced ETF 2010-2025': (2010, 2025, REG['ETF'], 'introduced'),
                                        'GP 2010-2025 (both lineages)': (2010, 2025, l1 == 9, 'introduced')}.items():
        tt = (yrs >= y0) & (yrs <= y1); lp = lam[tt].mean(0); den = NA[tt].mean(0); occ = den >= 1e-4 * den.max()
        ts = occ & (lp < 1) & rm; vsrc = occ & (lp >= 1)
        dk, isrc = nearest_km(vsrc, ts); src = np.zeros(len(LR), bool); src[isrc] = True
        imm = Fy['imm'][tt].sum(0); nim = Fy['nat_imm'][tt].sum(0); ng2 = Fy['nat_gt2'][tt].sum(0); g2 = Fy['gt2'][tt].sum(0)
        ok = ts & (imm > 0)
        mu = (MEAN['juv_n'], MEAN['ad_n']) if lineage == 'native' else (MEAN['juv_i'], MEAN['ad_i'])
        own_j = iota * OWN['juv_n'] + (1 - iota) * OWN['juv_i']; own_a = iota * OWN['ad_n'] + (1 - iota) * OWN['ad_i']
        pj_m, pa_m = pj[tt].mean(0), pa[tt].mean(0)
        edges_out[name] = dict(occ_true_sinks=int(ts.sum()), edge_sources=int(src.sum()),
                               width_km=q(dk), width_in_juv_means=q(dk / mu[0]), width_in_adult_means=q(dk / mu[1]),
                               native_share_of_immigrants=q(nim[ok] / imm[ok]), native_beyond_2x_share=q(ng2[ok] / imm[ok]),
                               introduced_beyond_2x_share=q((g2 - ng2)[ok] / imm[ok]), all_beyond_2x_share=q(g2[ok] / imm[ok]),
                               edge_source_departure_juv=q(pj_m[src]), edge_source_departure_ad=q(pa_m[src]),
                               edge_source_realized_leaving_juv=q((pj_m * (1 - own_j))[src]), edge_source_realized_leaving_ad=q((pa_m * (1 - own_a))[src]),
                               edge_source_iota=q(iota[src]), means_used_km=mu)
        log(name, {k: (v['median'] if isinstance(v, dict) and 'median' in v else v) for k, v in edges_out[name].items()})
    json.dump(dict(decades=dec, edges=edges_out, core_rule='decade: occupied & viable & density >= 90th pct of occupied (C not available per decade)'),
              open(f'{OUT}/tail_t4.json', 'w'), indent=1)
    log('T4DONE')
