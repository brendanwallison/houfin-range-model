"""l2_ancestry.py (12-08, editor request item 3): exact ancestry by CEC Level II region at lag 10 (A = MAP_A_T2025_t2015.npy,
geo_cand2.py) plus a Sagarin & Gaines check (are the distant sources the abundant cores?). CAND2 best fit; provisional.
Destinations (occupied by the 11-17 rule, 2010-25): habitat sinks (potential growth < 1) and strong sources (C > 1.05).
Origins: strong sources of the 2010-25 era (t0 = 2015), occupied by the same rule.
Per L2 region (destination cell's L2), breeder-weighted over destination cells:
  share of ancestry in strong sources; median distance of the strong-source ancestry (weighted median over destinations of each
  destination's median); share of the strong-source ancestry beyond 1x the juvenile movers mean (201 km).
Sagarin & Gaines: each origin strong source's breeder-density percentile among occupied cells (2010-25 era-mean breeders);
ancestry-weighted mean percentile of a destination class's strong-source ancestry, split near (<= 201 km) vs far (> 201 km),
and the share of far ancestry from the top density decile. Output MASSFX_CAND2/geo/MAP_L2_lag10.json + .md"""
import json
import numpy as np

G = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/geo'; C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache'
m = np.load(f'{C}/MAP.npz', allow_pickle=True); meta = np.load(f'{C}/meta.npz', allow_pickle=True)
lat, lon, l1, l2, years = meta['lat'], meta['lon'], meta['l1'], meta['l2'], meta['years']
L2 = json.loads(str(meta['l2meta']))
YJ = json.load(open('/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/reach_spec.json'))['yardsticks_km']['juv_intro_movers']
xyz = np.stack([np.cos(np.radians(lat)) * np.cos(np.radians(lon)), np.cos(np.radians(lat)) * np.sin(np.radians(lon)), np.sin(np.radians(lat))], 1)
D = 6371.0 * np.arccos(np.clip(xyz @ xyz.T, -1, 1)); np.fill_diagonal(D, 0.)
ty = (years >= 2010) & (years <= 2025); occ = (m['mated'][ty].astype(np.float32) >= .5).mean(0) >= .5
Cc = np.nan_to_num(m['C_2010_2025'], nan=-1.); lp = m['lampot_2010_2025']; N = m['den_2010_2025'].astype(np.float64)
src = occ & (Cc > 1.05)
pct = np.zeros(len(N)); oi = np.where(occ)[0]; pct[oi] = (np.argsort(np.argsort(N[oi])) + .5) / len(oi)   # density percentile
A = np.load(f'{G}/MAP_A_T2025_t2015.npy').astype(np.float64)
DEST = {'habitat_sink': occ & (lp < 1), 'strong_source': src}


def wmed_cols(Dc, Wc):
    o = np.argsort(Dc, axis=0); Ds = np.take_along_axis(Dc, o, 0); Ws = np.take_along_axis(Wc, o, 0)
    cw = np.cumsum(Ws, 0); tot = cw[-1]; k = (cw >= .5 * tot[None]).argmax(0)
    return np.where(tot > 0, Ds[k, np.arange(Dc.shape[1])], np.nan)


def wmedian(v, w):
    ok = np.isfinite(v) & (w > 0)
    if not ok.any():
        return float('nan')
    v, w = v[ok], w[ok]; o = np.argsort(v); cw = np.cumsum(w[o]) / w.sum()
    return float(v[o][min(np.searchsorted(cw, .5), len(v) - 1)])


res = {}; rows = []
groups = {f"L1_{n}": (l1 == c) if c else np.isin(l1, [6, 7, 10, 11, 12, 13]) for n, c in (('GP', 9), ('ETF', 8), ('West', 0))}
for k in np.unique(l2):
    meta2 = L2.get(str(int(k)), {}); groups[f"L2_{meta2.get('code', k)} {meta2.get('name', '')}".strip()] = l2 == k
for cn, dm in DEST.items():
    for g, gm in groups.items():
        J = np.where(dm & gm)[0]
        if len(J) < 3:
            continue
        As = A[:, J] * src[:, None]; Dj = D[:, J]; w = N[J]; sh = As.sum(0)
        med = wmed_cols(Dj, As)
        far = (As * (Dj > YJ)).sum(0) / np.maximum(sh, 1e-30)
        nearW = As * (Dj <= YJ); farW = As * (Dj > YJ)
        pnear = float((nearW * pct[:, None]).sum() / max(nearW.sum(), 1e-30)); pfar = float((farW * pct[:, None]).sum() / max(farW.sum(), 1e-30))
        top10 = float((farW * (pct[:, None] >= .9)).sum() / max(farW.sum(), 1e-30))
        r = dict(cells=int(len(J)), breeders=float(w.sum()), src_share=float((sh * w).sum() / w.sum()), med_src_km=wmedian(med, w),
                 beyond_1x_juv=float((far * w).sum() / w.sum()), src_density_pct_near=pnear, src_density_pct_far=pfar, far_from_top_decile=top10)
        res[f'{cn}|{g}'] = r; rows.append((cn, g, r))
json.dump(dict(yardstick_km=YJ, lag=10, rows=res), open(f'{G}/MAP_L2_lag10.json', 'w'), indent=1)
md = [f'# Exact ancestry of 2025 breeders by CEC region, lag 10 (CAND2 best fit; provisional). Yardstick: juvenile movers mean {YJ:.0f} km', '',
      'Density percentile = origin strong source\'s rank in 2010-25 era-mean breeders among occupied cells (0.5 = median cell); weighted by ancestry.', '',
      '| destination | region | cells | strong-source ancestry share | median distance of it (km) | share beyond 201 km | density pct of near sources | of far sources | far ancestry from top-decile cells |',
      '|---|---|---|---|---|---|---|---|---|']
for cn, g, r in rows:
    md.append(f"| {cn} | {g} | {r['cells']} | {r['src_share']:.2f} | {r['med_src_km']:.0f} | {r['beyond_1x_juv']:.2f} | {r['src_density_pct_near']:.2f} | {r['src_density_pct_far']:.2f} | {r['far_from_top_decile']:.2f} |")
open(f'{G}/MAP_L2_lag10.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
