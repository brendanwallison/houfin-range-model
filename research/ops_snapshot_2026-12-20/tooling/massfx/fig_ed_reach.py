"""Extended Data figure (editor item 4, 12-08): reach of source abundance into sinks, from EXACT outputs only (CAND2 best fit;
provisional). a, median distance of each occupied destination cell's strong-source ancestry, lag 10 (geo MAP_A_T2025_t2015),
habitat sinks vs strong sources, by CEC Level I region (breeder-weighted quantile bars); b, 2025 habitat-sink breeders retained
after cutting source exports from 2010: left, all exports cut, against distance to the nearest cut source (export_cut_*.npz);
right, only exports landing beyond D cut, against D (export_cut_dist.json); c, map of the median strong-source ancestry
distance of occupied habitat-sink cells (lag 10). Occupied = 11-17 rule (mated fraction >= .5 in >= half of 2010-25).
Output MASSFX_CAND2/figures/ed_reach_provisional.png + .pdf (no TIF)."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

O = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2'; C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache'
m = np.load(f'{C}/MAP.npz', allow_pickle=True); meta = np.load(f'{C}/meta.npz', allow_pickle=True)
lat, lon, l1, years = meta['lat'], meta['lon'], meta['l1'], meta['years']
YJ = json.load(open(f'{O}/reach_spec.json'))['yardsticks_km']['juv_intro_movers']
xyz = np.stack([np.cos(np.radians(lat)) * np.cos(np.radians(lon)), np.cos(np.radians(lat)) * np.sin(np.radians(lon)), np.sin(np.radians(lat))], 1)
D = 6371.0 * np.arccos(np.clip(xyz @ xyz.T, -1, 1)); np.fill_diagonal(D, 0.)
ty = (years >= 2010) & (years <= 2025); occ = (m['mated'][ty].astype(np.float32) >= .5).mean(0) >= .5
Cc = np.nan_to_num(m['C_2010_2025'], nan=-1.); lp = m['lampot_2010_2025']; N = m['den_2010_2025'].astype(np.float64)
src = occ & (Cc > 1.05); hs = occ & (lp < 1)
REG = [('Great Plains', l1 == 9), ('Eastern Temperate\nForests', l1 == 8), ('West', np.isin(l1, [6, 7, 10, 11, 12, 13]))]
COL = ['#c0712c', '#2d6a9f', '#6b8e23']; INK = '#333333'; MUTED = '#777777'
A = np.load(f'{O}/geo/MAP_A_T2025_t2015.npy').astype(np.float64)


def med_src_dist(J):
    As = A[:, J] * src[:, None]; Dj = D[:, J]
    o = np.argsort(Dj, axis=0); Ds = np.take_along_axis(Dj, o, 0); Ws = np.take_along_axis(As, o, 0)
    cw = np.cumsum(Ws, 0); tot = cw[-1]; k = (cw >= .5 * tot[None]).argmax(0)
    return np.where(tot > 0, Ds[k, np.arange(len(J))], np.nan)


def wq(v, w, qs):
    ok = np.isfinite(v); v, w = v[ok], w[ok]; o = np.argsort(v); cw = np.cumsum(w[o]) / w.sum()
    return [float(v[o][min(np.searchsorted(cw, q), len(v) - 1)]) for q in qs]


fig = plt.figure(figsize=(12, 9.2)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.25], width_ratios=[1.15, 1, 1])
# ---- a
ax = fig.add_subplot(gs[0, 0]); xt = []
for i, (nm, gm) in enumerate(REG):
    for jcls, (cls, mask, hatch) in enumerate((('sources', src, None), ('sinks', hs, '//'))):
        J = np.where(mask & gm)[0]; v = med_src_dist(J); q = wq(v, N[J], [.1, .25, .5, .75, .9]); x0 = i * 2.6 + jcls
        ax.add_patch(plt.Rectangle((x0 - .32, q[1]), .64, q[3] - q[1], facecolor=COL[i] if cls == 'sinks' else 'white',
                                   edgecolor=COL[i], lw=1.5, hatch=None))
        ax.plot([x0, x0], [q[0], q[1]], color=COL[i], lw=1); ax.plot([x0, x0], [q[3], q[4]], color=COL[i], lw=1)
        ax.plot([x0 - .32, x0 + .32], [q[2], q[2]], color=INK if cls == 'sources' else 'white', lw=2)
        ax.text(x0, q[4] + 12, f'{q[2]:.0f}', ha='center', fontsize=7, color=INK)
        xt.append((x0, 'sources' if cls == 'sources' else 'sinks'))
ax.axhline(YJ, color=MUTED, lw=.8, ls='--'); ax.text(.02, .98, f'dashed line: juvenile movers mean, {YJ:.0f} km\nopen boxes: strong sources; filled: habitat sinks', transform=ax.transAxes, fontsize=6.5, color=MUTED, ha='left', va='top')
ax.set_xticks([p for p, _ in xt]); ax.set_xticklabels([t for _, t in xt], fontsize=7)
for i, (nm, _) in enumerate(REG):
    ax.text(i * 2.6 + .5, -0.16, nm, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=8, color=COL[i])
ax.set_ylabel('Median distance of strong-source ancestry (km)'); ax.set_xlim(-.7, 2 * 2.6 + 1.7); ax.set_ylim(0, 800)
ax.set_title('a  Ancestry of 2025 breeders, 10 years back', loc='left', fontsize=9)
ax.spines[['top', 'right']].set_visible(False)
# ---- b (left): full cut, by distance to the nearest cut source
bins = np.array([0, 80, 160, 240, 320, 480, 800]); bc = .5 * (bins[1:] + bins[:-1])
ref = np.load(f'{O}/export_cut_none.npz')['Na'][-1].astype(np.float64)
bl = fig.add_subplot(gs[0, 1])
for v, ls, lab in (('strong', '-', 'strong sources (C > 1.05)'), ('all', '--', 'all sources (C >= 1)')):
    z = np.load(f'{O}/export_cut_{v}.npz'); cut = z['Na'][-1].astype(np.float64); sm = z['src']
    dn = 6371.0 * np.arccos(np.clip((xyz @ xyz[sm].T).max(1), -1, 1))
    for i, (nm, gm) in enumerate(REG):
        y = []
        for a_, b_ in zip(bins[:-1], bins[1:]):
            k = hs & gm & ~sm & (dn >= a_) & (dn < b_)
            y.append(cut[k].sum() / ref[k].sum() if k.sum() >= 3 else np.nan)
        bl.plot(bc, y, ls=ls, color=COL[i], lw=2, marker='o', ms=3, label=(nm.replace('\n', ' ') if v == 'strong' else None))
bl.plot([], [], color=MUTED, ls='-', label='strong sources cut'); bl.plot([], [], color=MUTED, ls='--', label='all sources cut')
bl.axvline(YJ, color=MUTED, lw=.8, ls=':')
bl.set_ylim(0, 1.05); bl.set_xlim(0, 800); bl.set_xlabel('Distance to the nearest cut source (km)'); bl.set_ylabel('2025 habitat-sink breeders retained')
bl.set_title('b  All source exports cut from 2010', loc='left', fontsize=9)
bl.spines[['top', 'right']].set_visible(False)
# ---- b (right): cut only beyond D
br = fig.add_subplot(gs[0, 2]); J = json.load(open(f'{O}/export_cut_dist.json')); Ds = J['D_km']
for v, ls in (('strong', '-'), ('all', '--')):
    for i, (nm, key) in enumerate((('GP', 'GP'), ('ETF', 'ETF'), ('West', 'West'))):
        y = [J['variants'][f'{v}_D{d}'][f'habitat_sink_retained_{key}'] for d in Ds]
        br.plot(Ds, y, ls=ls, color=COL[i], lw=2, marker='o', ms=3)
    br.plot(Ds, [J['variants'][f'{v}_D{d}']['sources_retained'] for d in Ds], ls=ls, color=MUTED, lw=1)
br.text(810, .995, 'sources\nthemselves', fontsize=6.5, color=MUTED, va='top')
h_, l_ = bl.get_legend_handles_labels(); br.legend(h_, l_, frameon=False, fontsize=7, loc='lower right')
br.axvline(YJ, color=MUTED, lw=.8, ls=':'); br.set_ylim(0, 1.05); br.set_xlim(0, 900)
br.set_xlabel('Cut only exports landing beyond D (km)'); br.set_title('   Only distant exports cut', loc='left', fontsize=9)
br.spines[['top', 'right']].set_visible(False)
# ---- c map
cm_ = fig.add_subplot(gs[1, :]); Jh = np.where(hs)[0]; v = med_src_dist(Jh)
cm_.scatter(lon, lat, s=6, c='#e4e4e4', marker='s', lw=0)
sc = cm_.scatter(lon[Jh], lat[Jh], s=9, c=np.minimum(v, 700), cmap='viridis_r', vmin=50, vmax=700, marker='s', lw=0)
cb = fig.colorbar(sc, ax=cm_, shrink=.75, pad=.01); cb.set_label('Median distance of strong-source ancestry, 10 years back (km; capped at 700)', fontsize=8)
cm_.set_aspect(1.25); cm_.set_xlabel('Longitude'); cm_.set_ylabel('Latitude')
cm_.set_title('c  Occupied habitat-sink cells (potential growth < 1), 2010-2025', loc='left', fontsize=9)
fig.suptitle('Reach of source abundance into sinks. Best fit, provisional (no posterior intervals)', fontsize=10)
fig.tight_layout(rect=(0, .01, 1, .97))
fig.savefig(f'{O}/figures/ed_reach_provisional.png', dpi=200); fig.savefig(f'{O}/figures/ed_reach_provisional.pdf'); print('ok')
