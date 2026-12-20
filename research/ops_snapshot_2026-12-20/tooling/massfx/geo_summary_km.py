"""geo_summary.py (12-08): summary of the exact CAND2 ancestry matrices (geo_cand2.py) aimed at the reach question
(port of postpk/geo_targeted.py, 11-18). A[i, j] = share of destination cell j's 2025 breeders descended from origin cell i's
end-of-year-t0 population (columns sum to 1). Destination classes, era 2010-25, occupied by the 11-17 rule (mated fraction >= .5
in >= half the era's years): strong source C > 1.05, near-replacement .95-1.05, strong sink C < .95, habitat sink (potential
growth < 1). Origins classed by the C of the era containing t0 (occupied by the same rule in that era; strong source C > 1.05).
Per class x region x lag, breeder-weighted over destination cells:
  med_all        median distance of ALL ancestry
  src_share      share of ancestry sitting in strong sources
  med_src        median distance of the strong-source part ("source catchment")
  beyond_*       share of the strong-source ancestry farther than 1x / 2x the juvenile and adult movers means, and 1x the
                 juvenile all-birds mean
Strong sources (destination class) are the isolation-by-distance baseline: sinks show reach only where they differ from it.
usage: geo_summary.py TAG  -> MASSFX_CAND2/geo/<TAG>_summary.json + .md"""
import json, sys
import numpy as np

TAG = sys.argv[1] if len(sys.argv) > 1 else 'MAP'
G = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/geo'; C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache'
m = np.load(f'{C}/MAP.npz', allow_pickle=True); meta = np.load(f'{C}/meta.npz', allow_pickle=True)
lat, lon, l1, years = meta['lat'], meta['lon'], meta['l1'], meta['years']
Y = json.load(open('/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/reach_spec.json'))['yardsticks_km']
YJ, YA, YJall = 197.260966779352, 149.20661994532497, Y['juv_intro_allbirds']   # analytic kernel means (lk_mean_km)
R_E = 6371.0
xyz = np.stack([np.cos(np.radians(lat)) * np.cos(np.radians(lon)), np.cos(np.radians(lat)) * np.sin(np.radians(lon)), np.sin(np.radians(lat))], 1)
D = R_E * np.arccos(np.clip(xyz @ xyz.T, -1, 1)); np.fill_diagonal(D, 0.)           # (origin, dest)
REG = {'GP': l1 == 9, 'ETF': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13]), 'ALL': np.ones_like(l1, bool)}
ERA_OF = lambda y: next(e for e in ['1902_1950', '1951_1965', '1966_1993', '1994_2009', '2010_2025'] if int(e[:4]) <= y <= int(e[5:]))


def occ_rule(e):
    lo, hi = int(e[:4]), int(e[5:]); ty = (years >= lo) & (years <= hi)
    return (m['mated'][ty].astype(np.float32) >= .5).mean(0) >= .5


def wmed_cols(Dcol, Wcol):
    """weighted median over origins for each destination column."""
    o = np.argsort(Dcol, axis=0); Ds = np.take_along_axis(Dcol, o, 0); Ws = np.take_along_axis(Wcol, o, 0)
    cw = np.cumsum(Ws, 0); tot = cw[-1]; k = (cw >= .5 * tot[None]).argmax(0)
    return np.where(tot > 0, Ds[k, np.arange(Dcol.shape[1])], np.nan)


e = '2010_2025'; occ = occ_rule(e); Cc = np.nan_to_num(m[f'C_{e}'], nan=-1.); lp = m[f'lampot_{e}']; N = m[f'den_{e}'].astype(np.float64)
DEST = {'strong_source': occ & (Cc > 1.05), 'near_replacement': occ & (Cc >= .95) & (Cc <= 1.05), 'strong_sink': occ & (Cc < .95),
        'habitat_sink': occ & (lp < 1)}
res = {}; md = [f'# Exact ancestry of 2025 breeders ({TAG}; CAND2; provisional)', '',
                f'Yardsticks: juvenile movers mean {YJ:.0f} km, adult movers mean {YA:.0f} km, juvenile all-birds mean {YJall:.0f} km', '',
                '| lag | destination class | region | cells | strong-source ancestry share | median distance, all ancestry (km) | median distance, strong-source ancestry (km) | strong-source ancestry beyond 1x juv movers | beyond 2x | beyond 1x adult movers |',
                '|---|---|---|---|---|---|---|---|---|---|']
for t0 in (2024, 2015, 2005):
    try:
        A = np.load(f'{G}/{TAG}_A_T2025_t{t0}.npy').astype(np.float64)
    except FileNotFoundError:
        continue
    eo = ERA_OF(t0); occo = occ_rule(eo); Co = np.nan_to_num(m[f'C_{eo}'], nan=-1.)
    srcO = occo & (Co > 1.05)
    lag = 2025 - t0; res[lag] = {}
    for cn, dm in DEST.items():
        for g, gm in REG.items():
            J = np.where(dm & gm)[0]
            if len(J) == 0:
                continue
            Aj = A[:, J]; Dj = D[:, J]; w = N[J]
            med_all = wmed_cols(Dj, Aj)
            As = Aj * srcO[:, None]; share = As.sum(0)
            med_src = wmed_cols(Dj, As)
            b1 = (As * (Dj > YJ)).sum(0) / np.maximum(share, 1e-30); b2 = (As * (Dj > 2 * YJ)).sum(0) / np.maximum(share, 1e-30)
            ba = (As * (Dj > YA)).sum(0) / np.maximum(share, 1e-30)
            ok = share > 0
            wm = lambda v, k=None: float(np.nansum((v * w)[ok if k is None else k]) / max(w[ok if k is None else k].sum(), 1e-30))
            def wmedian(v):
                vv, ww = v[ok], w[ok]; o = np.argsort(vv); cw = np.cumsum(ww[o]) / ww.sum()
                return float(vv[o][min(np.searchsorted(cw, .5), len(vv) - 1)]) if ok.any() else float('nan')
            r = dict(cells=int(len(J)), src_share=float((share * w).sum() / w.sum()), med_all=wmedian(np.nan_to_num(med_all)),
                     med_src=wmedian(np.nan_to_num(med_src)), beyond_1x_juv=wm(b1), beyond_2x_juv=wm(b2), beyond_1x_ad=wm(ba))
            res[lag].setdefault(cn, {})[g] = r
            if g in ('GP', 'ETF', 'West', 'ALL'):
                md.append(f"| {lag} | {cn} | {g} | {r['cells']} | {r['src_share']:.2f} | {r['med_all']:.0f} | {r['med_src']:.0f} | {r['beyond_1x_juv']:.2f} | {r['beyond_2x_juv']:.2f} | {r['beyond_1x_ad']:.2f} |")
json.dump(res, open(f'{G}/{TAG}_summary_km197.json', 'w'), indent=1); open(f'{G}/{TAG}_summary_km197.md', 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
