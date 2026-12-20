import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
a0 = "F.save(figC, 'ed6_contribution_eras', capC, a, rec.get('class_transitions'))"
assert s.count(a0) == 1
blk = a0 + '''
# ---- SI: change in C between the survey eras (old ED6a bottom row), cells occupied in both eras
figD = plt.figure(figsize=(F.W2, 62 * F.MM)); gsD = figD.add_gridspec(1, 2, left=.01, right=.99, top=.92, bottom=.2, wspace=.05)
dC_rec = {}; dCs = []
for e0, e1 in (('1966_1993', '1994_2009'), ('1994_2009', '2010_2025')):
    C0, C1 = D.stack(f'C_{e0}')[0], D.stack(f'C_{e1}')[0]
    bo = D.stack(f'occ_{e0}')[0].astype(bool) & D.stack(f'occ_{e1}')[0].astype(bool) & np.isfinite(C0) & np.isfinite(C1)
    dCs.append((e0, e1, np.where(bo, C1 - C0, np.nan), bo, D.stack(f'den_{e1}')[0]))
lim = max(float(np.nanpercentile(np.abs(np.concatenate([d[2][np.isfinite(d[2])] for d in dCs])), 98)), .02); lim = float(np.ceil(lim * 20) / 20)
for j, (e0, e1, dC, bo, w1) in enumerate(dCs):
    axD = figD.add_subplot(gsD[j]); F.base_map(axD, G, rows, cols)
    imD = F.field(axD, dC, rows, cols, cmap=F.diverging(), norm=TwoSlopeNorm(0., -lim, lim))
    lab_ = e0.replace('_', '–') + ' to ' + e1.replace('_', '–'); F.letter(axD, 'ab'[j], 0, 1.0); axD.text(.06, 1.0, lab_, transform=axD.transAxes, fontsize=6.5, va='bottom')
    dC_rec[lab_] = dict(breeder_weighted_dC=float(np.nansum(dC[bo] * w1[bo]) / w1[bo].sum()), cells_both=int(bo.sum()))
F.cbar(figD, imD, figD.add_axes([.35, .1, .3, .025]), 'Change in contribution C (later minus earlier era)', [-lim, 0, lim])
F.save(figD, 'S_contribution_change', ("**Supplementary Fig. | Change in contribution between the survey eras.** Change in Runge contribution C of each cell occupied in both eras, "
       "1966–1993 to 1994–2009 (a) and 1994–2009 to 2010–2025 (b); blue, C rose; red, C fell. Breeder-weighted mean change (later-era breeders): "
       + '; '.join(f"{k}, {v['breeder_weighted_dC']:+.3f}" for k, v in dC_rec.items()) + ". Best fit; provisional (no posterior intervals). Albers equal-area projection; dashed outline, Great Plains." + chr(10)), a, dC_rec)'''
s = s.replace(a0, blk)
open(p, 'w', encoding='utf-8').write(s); print('ok')
