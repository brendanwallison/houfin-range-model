"""12-16 standard readout table: ro_table.py ARM.npz BASE.npz OUT.md [LABEL]
Vital rates (Sa, Sj, Fmax, potential growth lam = Sa + Sj*Fmax) by CEC Level I region (GP 9, ETF 8, West 6,7,10-13) and era,
averaged over (A) all land cells, (B) occupied cells, (C) breeder-weighted occupied cells. Occupied (user rule 11-17): mated
fraction >= .5 in at least half of the era's years. Habitat sink = era-mean lam < 1; shares: occupied sinks of all land (standard 'land'), of occupied cells, of breeders; plus all sink cells of land.
'Suitable, unoccupied' = era-mean lam >= 1 but not occupied (share of land). Movement: realized leaving, resident shares,
kernel distances/shapes, departure slopes, Allee/founders/mixture. One number per cell; changes are arm - base."""
import sys, json, numpy as np
A, Bp, OUT = sys.argv[1:4]; LAB = sys.argv[4] if len(sys.argv) > 4 else A
g = np.load('/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/ro/dump_rfship.npz'); l1, rows, cols = g['l1'], g['rows'], g['cols']
REG = [('Great Plains', [9]), ('Eastern forests', [8]), ('West', [6, 7, 10, 11, 12, 13])]
ERAS = [(1902, 1950), (1951, 1965), (1966, 1993), (1994, 2009), (2010, 2025)]
def load(p):
    d = np.load(p); T = d['Sa_flat'].shape[0]
    Sa, Sj, F = (d[k].reshape(T, -1).astype(np.float64) for k in ('Sa_flat', 'Sj_flat', 'Fmax_flat'))
    assert Sa.shape[1] == l1.size
    return dict(Sa=Sa, Sj=Sj, F=F, lam=Sa + Sj * F, Na=d['Na_grid'][:, rows, cols].astype(np.float64),
                M=d['mated'][:, rows, cols].astype(np.float64), obj=float(d['objective']),
                s={k[3:]: d[k] for k in d.files if k.startswith('s__')})
def era_stats(D, m, y0, y1):
    sl = slice(y0 - 1902, y1 - 1902 + 1); n = D['Na'][sl].mean(0)
    occ = m & ((D['M'][sl] >= .5).mean(0) >= .5)
    o = {}
    for k in ('Sa', 'Sj', 'F', 'lam'):
        v = D[k][sl].mean(0)
        o[k] = (v[m].mean(), v[occ].mean() if occ.any() else np.nan, (v[occ] * n[occ]).sum() / n[occ].sum() if occ.any() and n[occ].sum() > 0 else np.nan)
    lam = D['lam'][sl].mean(0); sink = lam < 1
    o['sink'] = ((sink & occ)[m].mean(), sink[occ].mean() if occ.any() else np.nan,
                 (n[occ] * sink[occ]).sum() / n[occ].sum() if occ.any() and n[occ].sum() > 0 else np.nan)
    o['suit_unocc'] = ((~sink) & m & ~occ).sum() / m.sum(); o['n_occ'] = int(occ.sum()); o['sink_all'] = sink[m].mean()
    return o
a, b = load(A), load(Bp); L = [f'# Standard readout: {LAB}', f'objective {a["obj"]:.2f} (base {b["obj"]:.2f}, change {a["obj"] - b["obj"]:+.2f}; better is lower)', '']
J = {'label': LAB, 'objective': a['obj'], 'base_objective': b['obj'], 'regions': {}}
for rn, codes in REG:
    m = np.isin(l1, codes); J['regions'][rn] = {}
    L += [f'## {rn}: potential growth and vital rates, change x1000 (arm - base)', '',
          '| Era | Growth, all land | Growth, occupied | Growth, breeder-wtd | Adult surv., occupied | Juv. surv., occupied | Fecundity, occupied | Occupied cells | Occupied cells, base |',
          '|---|---|---|---|---|---|---|---|---|']
    for y0, y1 in ERAS:
        sa, sb = era_stats(a, m, y0, y1), era_stats(b, m, y0, y1); J['regions'][rn][f'{y0}-{y1}'] = {'arm': sa, 'base': sb}
        d = lambda k, i: 1000 * (sa[k][i] - sb[k][i])
        L.append(f'| {y0}-{y1} | {d("lam",0):+.1f} | {d("lam",1):+.1f} | {d("lam",2):+.1f} | {d("Sa",1):+.1f} | {d("Sj",1):+.1f} | {d("F",1):+.1f} | {sa["n_occ"]} | {sb["n_occ"]} |')
    L += ['', f'## {rn}: habitat sinks (era-mean growth < 1), share in percent', '',
          '| Era | Occupied sinks of land, arm | Same, base | Of occupied, arm | Same, base | Of breeders, arm | Same, base | Suitable unoccupied, arm | Same, base | All sink cells of land, arm | Same, base |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    for y0, y1 in ERAS[1:]:
        sa, sb = J['regions'][rn][f'{y0}-{y1}']['arm'], J['regions'][rn][f'{y0}-{y1}']['base']
        L.append(f'| {y0}-{y1} | ' + ' | '.join(f'{100 * x:.1f}' for x in (sa['sink'][0], sb['sink'][0], sa['sink'][1], sb['sink'][1], sa['sink'][2], sb['sink'][2], sa['suit_unocc'], sb['suit_unocc'], sa['sink_all'], sb['sink_all'])) + ' |')
    L.append('')
MV = ['leave_real_nat_juv', 'leave_real_nat_ad', 'leave_real_out_juv', 'leave_real_out_ad', 'leave_pop_nat_ad', 'leave_pop_out_ad',
      'resident_share_nat', 'resident_share_out', 'adult_res_rho', 'disp_real_km_nat_juv', 'disp_real_km_nat_ad', 'disp_real_km_out_juv',
      'disp_real_km_out_ad', 'disp_mover_km_nat_juv', 'disp_mover_km_nat_ad', 'disp_mover_km_out_juv', 'disp_mover_km_out_ad',
      'lk_mean_km_juv', 'lk_mean_km_ad', 'natk_mean_km_juv', 'natk_mean_km_ad', 'lk_shape_juv', 'lk_shape_ad', 'natk_shape_z_juv', 'natk_shape_z_ad',
      'depf_juv_b', 'depf_ad_b', 'depf_juv_c', 'depf_ad_c', 'intro_mix_end', 'n50_raw', 'log_inv_total', 'rh_q_bbl', 'rh_q_natal', 'rh_q_report']
# 12-17 (user): vague plausibility of the vital-rate fields, not only their means. Era-mean value per OCCUPIED cell;
# 5th / 50th / 95th percentile and max, arm beside base. K in route counts (K_flat x k_level_route_counts / k_level).
def _vr(p):
    d = np.load(p); T = d['Sa_flat'].shape[0]
    sc = float(d['s__k_level_route_counts']) / float(d['s__k_level']) if 's__k_level' in d.files and float(d['s__k_level']) else np.nan
    return {'Sa': d['Sa_flat'].reshape(T, -1).astype(np.float64), 'Sj': d['Sj_flat'].reshape(T, -1).astype(np.float64),
            'F': d['Fmax_flat'].reshape(T, -1).astype(np.float64), 'K': d['K_flat'].reshape(T, -1).astype(np.float64) * sc}
_va, _vb = _vr(A), _vr(Bp); J['plaus'] = {}
_VN = [('Sa', 'Adult survival'), ('Sj', 'Juvenile survival'), ('F', 'Fecundity (max)'), ('K', 'Capacity (route counts)')]
L += ['## Vital-rate plausibility: occupied cells, era-mean per cell (5th / 50th / 95th percentile, max)', '',
      '| Region | Era | Rate | Arm 5% | Arm 50% | Arm 95% | Arm max | Base 5% | Base 50% | Base 95% | Base max |', '|---|---|---|---|---|---|---|---|---|---|---|']
for rn, codes in REG:
    m = np.isin(l1, codes)
    for y0, y1 in ERAS[2:]:
        sl = slice(y0 - 1902, y1 - 1902 + 1)
        oa = m & ((a['M'][sl] >= .5).mean(0) >= .5); ob = m & ((b['M'][sl] >= .5).mean(0) >= .5)
        for k, nm in _VN:
            qa = np.r_[np.quantile(_va[k][sl].mean(0)[oa], [.05, .5, .95]), _va[k][sl].mean(0)[oa].max()] if oa.any() else np.full(4, np.nan)
            qb = np.r_[np.quantile(_vb[k][sl].mean(0)[ob], [.05, .5, .95]), _vb[k][sl].mean(0)[ob].max()] if ob.any() else np.full(4, np.nan)
            J['plaus'][f'{rn}|{y0}-{y1}|{k}'] = (qa.tolist(), qb.tolist())
            L.append(f'| {rn} | {y0}-{y1} | {nm} | ' + ' | '.join(f'{v:.3g}' for v in np.r_[qa, qb]) + ' |')
L.append('')
L += ['## Movement and other scalars', '', '| Quantity | Arm | Base | Change |', '|---|---|---|---|']
J['scalars'] = {}
for k in MV:
    va = a['s'].get(k); vb = b['s'].get(k)
    if va is None and vb is None: continue
    fa = float(np.ravel(va)[0]) if va is not None and np.size(va) else np.nan; fb = float(np.ravel(vb)[0]) if vb is not None and np.size(vb) else np.nan
    J['scalars'][k] = (fa, fb); L.append(f'| {k} | {fa:.4g} | {fb:.4g} | {fa - fb:+.4g} |')
open(OUT, 'w').write('\n'.join(L) + '\n'); json.dump(J, open(OUT.replace('.md', '.json'), 'w'), default=float, indent=0); print('wrote', OUT)
