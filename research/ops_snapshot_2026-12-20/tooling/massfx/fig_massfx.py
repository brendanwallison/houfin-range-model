"""Figure: how far source abundance reaches into sinks, 2010-2025, CAND2 best fit (provisional). Reads nearest_raw.npz, chain_*.npz,
chain.json, MAP/meta caches. Panels: a, distance distributions for habitat sinks (nearest occupied source; median immigrant origin;
mean ultimate source) as breeder-weighted cumulative shares; b, occupancy and relative density of sink-habitat cells by distance from
the nearest occupied habitat source; c, by region, share of habitat-sink breeders whose mean ultimate source lies beyond the kernel
mean; d, map of the mean ultimate-source distance of each occupied habitat-sink cell."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

OUT = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2'; C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache'
J = json.load(open(f'{OUT}/chain.json')); KM = J['kernel_km']; e = '2010_2025'
z = np.load(f'{OUT}/chain_habitat_{e}.npz', allow_pickle=True); meta = np.load(f'{C}/meta.npz', allow_pickle=True)
w = z['wN']; INK = '0.2'
fig = plt.figure(figsize=(13, 8.6)); gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, .8])
# a: cumulative distributions
a = fig.add_subplot(gs[0, 0])
for v, lab, col, ls in ((z['near'], 'Nearest occupied source', '#7a7a7a', '-'), (np.nan_to_num(z['supply_med']), 'Median origin of immigrants', '#2d6a9f', '-'),
                        (z['u_mean'], 'Mean ultimate source (lineage)', '#c0712c', '-'), (z['u_90'], 'Radius of 90% of ancestry', '#c0712c', '--')):
    o = np.argsort(v); a.plot(v[o], np.cumsum(w[o]) / w.sum(), color=col, ls=ls, lw=2, label=lab)
for k, ls in (('natk_mean_km_juv', ':'), ('lk_mean_km_juv', '-')):
    a.axvline(KM[k], color=INK, ls=ls, lw=.8)
a.text(KM['lk_mean_km_juv'] + 8, .05, f"introduced juv.\nkernel mean {KM['lk_mean_km_juv']:.0f} km", fontsize=7, color=INK)
a.text(KM['natk_mean_km_juv'] + 6, .55, f"native\n{KM['natk_mean_km_juv']:.0f} km", fontsize=7, color=INK)
a.set_xlim(0, 900); a.set_ylim(0, 1); a.set_xlabel('Distance (km)'); a.set_ylabel('Cumulative share of habitat-sink breeders')
a.legend(frameon=False, fontsize=7, loc='lower right'); a.set_title('a  Distance from habitat sinks to their supply', loc='left', fontsize=9)
# b: profile
b = fig.add_subplot(gs[0, 1]); P = J[e]['profile']['bins']
x = np.array([(p['lo'] + p['hi']) / 2 for p in P][:-1]); occ = np.array([p['occupied_share'] for p in P][:-1]); rd = np.array([p['mean_rel_density'] for p in P][:-1])
b.plot(x, occ, 'o-', color='#2d6a9f', lw=2, label='Share of cells occupied'); b.set_ylim(0, 1.02); b.set_ylabel('Share occupied', color='#2d6a9f')
b2 = b.twinx(); b2.semilogy(x, rd, 's--', color='#c0712c', lw=1.5, label='Mean density / densest cell'); b2.set_ylabel('Mean density relative to densest cell (log)', color='#c0712c')
b.axvline(KM['lk_mean_km_juv'], color=INK, lw=.8)
pr = J[e]['profile']; b.text(.98, .97, f"fitted density decay length {pr['fitted_decay_length_km']:.0f} km\nreaction-diffusion length {pr['rd_length_km']:.0f} km",
                             transform=b.transAxes, ha='right', va='top', fontsize=7)
b.set_xlabel('Distance of a sink-habitat cell from the nearest occupied source (km)'); b.set_xlim(0, 800)
b.set_title('b  Penetration into sink habitat', loc='left', fontsize=9)
# c: by region
c = fig.add_subplot(gs[0, 2]); regs = ['GP', 'ETF', 'West']; H = J[e]['habitat']
vals = [H[g]['share_bw_ultimate_mean_gt_juv_mean'] for g in regs]
c.bar(regs, vals, color=['#c0712c', '#2d6a9f', '#6b8e23'], width=.6)
for i, g in enumerate(regs):
    c.text(i, vals[i] + .02, f"{vals[i]:.0%}\nmedian {H[g]['ultimate_source_median_km_bw_q50_q90'][0]:.0f} km", ha='center', fontsize=7)
c.set_ylim(0, 1.1); c.set_ylabel(f"Share of habitat-sink breeders whose mean\nultimate source is beyond {KM['lk_mean_km_juv']:.0f} km")
c.set_title('c  By region (CEC Level I)', loc='left', fontsize=9)
# d: map
d = fig.add_subplot(gs[1, :]); lat, lon = meta['lat'], meta['lon']
d.scatter(lon, lat, s=6, c='0.88', marker='s', lw=0)
S = z['S']; sc = d.scatter(lon[S], lat[S], s=9, c=np.minimum(z['u_mean'], 600), cmap='viridis_r', marker='s', lw=0, vmin=50, vmax=600)
cb = fig.colorbar(sc, ax=d, shrink=.8, pad=.01); cb.set_label('Mean ultimate-source distance (km; capped at 600)')
d.set_aspect(1.25); d.set_xlabel('Longitude'); d.set_ylabel('Latitude')
d.set_title('d  Occupied habitat-sink cells (potential growth < 1), 2010-2025', loc='left', fontsize=9)
fig.suptitle('How far source abundance reaches into sinks: CAND2 best fit, provisional (approximate contribution matrix)', fontsize=10)
fig.tight_layout(); fig.savefig(f'{OUT}/figures/massfx_2010_2025.png', dpi=150); print('ok')
