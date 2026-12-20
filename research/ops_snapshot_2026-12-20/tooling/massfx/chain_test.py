"""Mass-effect distance, steps 2-4 (12-08), CAND2 best fit (provisional, no posterior).

Approximate annual contribution matrix A[d, o] = next-year breeders in cell d per breeder in cell o:
  A[:, o] = C_o * ( wA_o [(1 - pA_o) e_o + pA_o KA_o] + wJ_o [(1 - pJ_o) e_o + pJ_o KJ_o] )
  C_o      Runge contribution (era, non-pulse years; finalfig cache)
  wA, wJ   adult vs recruit share of potential growth, Sa / (Sa + Sj Fmax) and its complement (era means)
  pA, pJ   era-mean departure probabilities (audit fields; departure = entry into the kernel, so some land back home)
  KA, KJ   per-origin kernels on the grid: learned distance-bin masses (kd_*, 27-km bins, bin 0 = own cell) spread evenly over
           the land cells of each bin; mixture iota_o x native + (1 - iota_o) x introduced
  Left out: habitat-dependent settlement, journey survival varying with path (C already nets mean journey loss), sea loss.
  CHECK: predicted immigrant breeders sum_{o != d} A[d,o] N_o against the model's audit immigrant breeders (era means).
Metrics:
  supply   for each occupied sink d, distribution of origin distance of its immigrant breeders (weights A[d,o] N_o, o != d)
  chain    backward lineage: B[d,o] = A[d,o] N_o / sum_o' A[d,o'] N_o'; sources absorbing. Absorption probabilities
           (I - Q)^-1 R give where each sink's breeders ultimately come from; also expected generations and expected number of
           sink-to-sink hops (stepping stones) before a source. Radius r50 / r90: distance within which 50 / 90 % of the
           sink's ultimate-source ancestry lies.
  profile  sink-habitat cells (potential growth < 1, any occupancy) binned by distance to the nearest occupied habitat source:
           occupancy share and mean density; fitted decay length vs the reaction-diffusion length sqrt(D / |ln lambda|),
           D = m E[r^2] / 4 (2-D, per year, m = mover share, E[r^2] from the kernel)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache'
OUT = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2'; os.makedirs(f'{OUT}/figures', exist_ok=True)
m = np.load(f'{C}/MAP.npz', allow_pickle=True); meta = np.load(f'{C}/meta.npz', allow_pickle=True)
lat, lon, l1, years, edges = meta['lat'], meta['lon'], meta['l1'], meta['years'], meta['kd_edges']
n = len(lat); R_E = 6371.0
xyz = np.stack([np.cos(np.radians(lat)) * np.cos(np.radians(lon)), np.cos(np.radians(lat)) * np.sin(np.radians(lon)), np.sin(np.radians(lat))], 1)
D = (R_E * np.arccos(np.clip(xyz @ xyz.T, -1, 1))).astype(np.float32); np.fill_diagonal(D, 0)
B_ = np.minimum((D / 27.0).astype(np.int32), len(edges) - 2)
cnt = np.zeros((n, len(edges) - 1), np.int32)
for o in range(n):
    cnt[o] = np.bincount(B_[o], minlength=len(edges) - 1)
REG = {'GP': l1 == 9, 'ETF': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13])}
ERAS = {'2010_2025': 4}
import os as _o; TR=float(_o.environ.get('MFX_TRUNC','0')); EQ=_o.environ.get('MFX_EQN')=='1'; TAG=_o.environ.get('MFX_TAG','test')
KM = json.load(open(f'{OUT}/nearest.json'))['kernel_km']


c0 = .5 * (edges[1:] + edges[:-1])
def kmat(kd):
    """column o = kernel from origin o over land cells (columns sum to 1 where every bin with mass has land)."""
    kd = kd.copy()
    if TR > 0:
        kd[c0 > TR] = 0
    K = kd[B_] / np.maximum(cnt[np.arange(n)[:, None], B_], 1)        # [o, d]
    K = K / K.sum(1, keepdims=True)
    return K.T.astype(np.float32)                                      # [d, o]


KJi, KAi, KJn, KAn = (kmat(m[k]) for k in ('kd_juv', 'kd_ad', 'kd_juv_nat', 'kd_ad_nat'))
iota = m['iota'].astype(np.float32)
KJ = KJn * iota[None] + KJi * (1 - iota[None]); KA = KAn * iota[None] + KAi * (1 - iota[None]); del KJi, KAi, KJn, KAn
c = .5 * (edges[1:] + edges[:-1])
Er2 = {k: float((m[k] * c * c).sum() / m[k].sum()) for k in ('kd_juv', 'kd_ad', 'kd_juv_nat', 'kd_ad_nat')}


def wq(v, w, qs):
    o = np.argsort(v); v, w = v[o], w[o]; cw = np.cumsum(w) / w.sum()
    return [float(v[min(np.searchsorted(cw, q), len(v) - 1)]) for q in qs]


res = {'kernel_km': KM, 'kernel_rms_km': {k: v ** .5 for k, v in Er2.items()}}
for e, ei in ERAS.items():
    lo, hi = (int(x) for x in e.split('_')); ty = (years >= lo) & (years <= hi)
    occ = m[f'occ_{e}']; N = m[f'den_{e}'].astype(np.float64); Cc = np.nan_to_num(m[f'C_{e}']); lp = m[f'lampot_{e}']
    Sa, Sj, F = m['Sa_era'][ei], m['Sj_era'][ei], m['Fmax_era'][ei]
    wA = Sa / np.maximum(Sa + Sj * F, 1e-12); wJ = 1 - wA
    pA = np.nanmean(m['audit_departure_p_adult'][ty], 0); pJ = np.nanmean(m['audit_departure_p_juvenile'][ty], 0)
    pA = np.nan_to_num(pA); pJ = np.nan_to_num(pJ)
    stay = Cc * (wA * (1 - pA) + wJ * (1 - pJ))
    A = (KA * (Cc * wA * pA)[None] + KJ * (Cc * wJ * pJ)[None]).astype(np.float64)
    A[np.arange(n), np.arange(n)] += stay
    A[:, ~occ] = 0                                                     # only occupied cells send
    Nf = N.copy()
    if EQ:
        so = occ & ~(occ & (lp < 1)); Nf[so] = np.median(N[so])
    flow = A * Nf[None]                                                 # [d, o] breeders produced in d by o's breeders
    imm_pred = flow.sum(1) - np.diag(flow)
    imm_aud = np.nanmean(m['audit_immigrant_breeders'][ty], 0)
    ok = occ & (imm_aud > 0)
    chk = dict(corr_log=float(np.corrcoef(np.log(imm_pred[ok] + 1e-12), np.log(imm_aud[ok] + 1e-12))[0, 1]),
               ratio_total=float(imm_pred[occ].sum() / imm_aud[occ].sum()),
               ratio_median=float(np.median(imm_pred[ok] / imm_aud[ok])))
    r = {'check_immigrants_vs_audit': chk}
    for sname, sink in (('habitat', occ & (lp < 1)),):
        src = occ & ~sink
        # supply distance (immigrants only)
        S = np.where(sink)[0]; fS = flow[S].copy(); fS[np.arange(len(S)), S] = 0
        sup = {'ALL': None}
        dd = D[S]; w = fS
        med = np.array([wq(dd[i], w[i], [.5])[0] if w[i].sum() > 0 else np.nan for i in range(len(S))])
        mean = (dd * w).sum(1) / np.maximum(w.sum(1), 1e-30)
        src_share_imm = fS[:, src].sum(1) / np.maximum(fS.sum(1), 1e-30)
        # backward chain: rows of B over occupied cells
        Bm = flow / np.maximum(flow.sum(1, keepdims=True), 1e-30)
        Q = Bm[np.ix_(S, S)]; Rm = Bm[np.ix_(S, np.where(src)[0])]
        Qnd = Q - np.diag(np.diag(Q))                                  # hops between distinct sinks
        Ninv = np.linalg.solve(np.eye(len(S)) - Q, np.eye(len(S)))
        Pabs = Ninv @ Rm                                               # [sink, source] ultimate-source probabilities
        gens = Ninv.sum(1)
        # expected number of sink->other-sink hops: chain on distinct moves only (self-loops removed, rows renormalised)
        tot = Qnd.sum(1) + Rm.sum(1); Qh = Qnd / np.maximum(tot, 1e-30)[:, None]
        hops = np.linalg.solve(np.eye(len(S)) - Qh, Qh.sum(1))
        Ds = D[np.ix_(S, np.where(src)[0])]
        u_med = np.array([wq(Ds[i], Pabs[i], [.5])[0] for i in range(len(S))])
        u_90 = np.array([wq(Ds[i], Pabs[i], [.9])[0] for i in range(len(S))])
        u_mean = (Ds * Pabs).sum(1) / np.maximum(Pabs.sum(1), 1e-30)
        near = Ds.min(1)
        wN = N[S]
        def block(mask):
            if mask.sum() == 0:
                return None
            ww = wN[mask]
            return dict(cells=int(mask.sum()), breeders=float(ww.sum()),
                        nearest_source_km_bw_q50_q90=wq(near[mask], ww, [.5, .9]),
                        supply_median_km_bw_q50_q90=wq(np.nan_to_num(med[mask]), ww, [.5, .9]),
                        supply_mean_km_bw_mean=float((np.nan_to_num(mean[mask]) * ww).sum() / ww.sum()),
                        immigrants_from_sources_share_bw=float((src_share_imm[mask] * ww).sum() / ww.sum()),
                        ultimate_source_median_km_bw_q50_q90=wq(u_med[mask], ww, [.5, .9]),
                        ultimate_source_r90_km_bw_q50_q90=wq(u_90[mask], ww, [.5, .9]),
                        ultimate_source_mean_km_bw=float((u_mean[mask] * ww).sum() / ww.sum()),
                        ultimate_over_nearest_bw=float(((u_mean[mask] / np.maximum(near[mask], 1)) * ww).sum() / ww.sum()),
                        generations_bw_mean=float((gens[mask] * ww).sum() / ww.sum()),
                        sink_hops_bw_mean=float((hops[mask] * ww).sum() / ww.sum()),
                        share_bw_ultimate_mean_gt_juv_mean=float(ww[u_mean[mask] > KM['lk_mean_km_juv']].sum() / ww.sum()),
                        share_bw_ultimate_mean_gt_2x_nearest=float(ww[u_mean[mask] > 2 * near[mask]].sum() / ww.sum()))
        regs = np.array([next((g for g, gm in REG.items() if gm[i]), 'other') for i in S])
        r[sname] = {'ALL': block(np.ones(len(S), bool)), **{g: block(regs == g) for g in REG}}
        if False:
            np.savez_compressed(f'{OUT}/chain_{sname}_{e}.npz', S=S, near=near, supply_med=med, supply_mean=mean, u_med=u_med, u_90=u_90,
                                u_mean=u_mean, gens=gens, hops=hops, wN=wN, regs=regs, src_share_imm=src_share_imm)
    # penetration profile: sink-habitat cells by distance to the nearest OCCUPIED habitat source
    hsrc = occ & (lp >= 1); sinkhab = lp < 1
    dn = D[np.ix_(np.where(sinkhab)[0], np.where(hsrc)[0])].min(1) if hsrc.any() else np.full(sinkhab.sum(), np.nan)
    rel = N[sinkhab] / np.nanmax(N[occ]); oc = occ[sinkhab]; lns = np.log(np.maximum(lp[sinkhab], 1e-3))
    bins = np.array([0, 40, 65, 95, 125, 160, 215, 270, 325, 400, 500, 650, 900, 3000])
    prof = []
    for a, b in zip(bins[:-1], bins[1:]):
        k = (dn >= a) & (dn < b)
        if k.sum():
            prof.append(dict(lo=float(a), hi=float(b), cells=int(k.sum()), occupied_share=float(oc[k].mean()),
                             mean_rel_density=float(rel[k].mean()), median_ln_lambda=float(np.median(lns[k]))))
    x = np.array([(p['lo'] + p['hi']) / 2 for p in prof]); y = np.array([p['mean_rel_density'] for p in prof])
    good = (y > 0) & (x > 40) & (x < 900)
    Lfit = float(-1 / np.polyfit(x[good], np.log(y[good]), 1)[0]) if good.sum() >= 3 else float('nan')
    mJ = float(np.average(pJ[occ], weights=N[occ])); Er2J = float(np.average([Er2['kd_juv'], Er2['kd_juv_nat']], weights=[1 - iota[occ].mean(), iota[occ].mean()]))
    Dd = mJ * Er2J / 4.0; lam_def = float(-np.median(lns[(dn > 40) & (dn < 400)]))
    r['profile'] = dict(bins=prof, fitted_decay_length_km=Lfit, D_km2_per_yr=Dd, median_abs_ln_lambda_40_400=lam_def,
                        rd_length_km=float(np.sqrt(Dd / lam_def)) if lam_def > 0 else float('nan'), mover_share_juv_bw=mJ, rms_juv_km=Er2J ** .5)
    res[e] = r
    print(e, json.dumps(chk))
    for sname in ('habitat',):
        for g in ('ALL', 'GP', 'ETF', 'West'):
            b = r[sname][g]
            if b:
                print(TAG, f"  {sname:12s} {g:5s} cells {b['cells']:4d}  near q50/90 {b['nearest_source_km_bw_q50_q90'][0]:.0f}/{b['nearest_source_km_bw_q50_q90'][1]:.0f}"
                      f"  supply med q50/90 {b['supply_median_km_bw_q50_q90'][0]:.0f}/{b['supply_median_km_bw_q50_q90'][1]:.0f}  imm<-src {b['immigrants_from_sources_share_bw']:.2f}"
                      f"  ult med q50/90 {b['ultimate_source_median_km_bw_q50_q90'][0]:.0f}/{b['ultimate_source_median_km_bw_q50_q90'][1]:.0f}"
                      f"  ult r90 q50 {b['ultimate_source_r90_km_bw_q50_q90'][0]:.0f}  ult/near {b['ultimate_over_nearest_bw']:.1f}  gens {b['generations_bw_mean']:.1f}  hops {b['sink_hops_bw_mean']:.2f}"
                      f"  >juvmean {b['share_bw_ultimate_mean_gt_juv_mean']:.2f}")
    p = r['profile']; print(f"  profile: L_fit {p['fitted_decay_length_km']:.0f} km, RD length {p['rd_length_km']:.0f} km (D {p['D_km2_per_yr']:.0f} km2/yr, |ln lam| {p['median_abs_ln_lambda_40_400']:.3f})")
    for q in p['bins']:
        print(f"    {q['lo']:.0f}-{q['hi']:.0f} km: cells {q['cells']:4d} occ {q['occupied_share']:.2f} reldens {q['mean_rel_density']:.2e} ln lam {q['median_ln_lambda']:.3f}")
json.dump(res, open(f'{OUT}/chain_{TAG}.json', 'w'), indent=1)
