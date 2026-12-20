import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def R(a, b):
    global s
    assert s.count(a) == 1, a[:70]; s = s.replace(a, b)
R("figC = plt.figure(figsize=(F.W1, 62 * F.MM))",
  "figC = plt.figure(figsize=(F.W2, 66 * F.MM))\ngsC = figC.add_gridspec(1, 3, width_ratios=[.82, 1, 1], left=.065, right=.995, top=.9, bottom=.2, wspace=.1)")
R("axC = figC.add_subplot(111);", "axC = figC.add_subplot(gsC[0]);")
R("axC.text(0, 1.0, 'Regional contribution by era', transform=axC.transAxes, fontsize=6.5, va='bottom')",
  """axC.text(0, 1.0, 'Regional contribution by era', transform=axC.transAxes, fontsize=6.5, va='bottom'); F.letter(axC, 'a', -.3, 1.0)
# ---- ED6 b, c: class transitions between the survey eras (suite 23e classes: source C > 1.05, at replacement, sink C < 0.95)
from matplotlib.colors import ListedColormap as _LC, BoundaryNorm as _BN
from matplotlib.patches import Patch as _P
_k3 = lambda v: np.where(np.isfinite(v), np.where(v > 1.05, 0., np.where(v < .95, 2., 1.)), np.nan)
TCOL = [F.BLUE[5], '#bdbdbd', F.RED[5], F.BLUE[2], F.RED[2], '#6e6e6e']
TLAB = ['stayed source', 'stayed at replacement', 'stayed sink', 'moved toward source', 'moved toward sink', 'shown in one era only']
_d0 = 0; rec['class_transitions'] = {}
for j, (e0, e1) in enumerate((('1966_1993', '1994_2009'), ('1994_2009', '2010_2025'))):
    C0, C1 = D.stack(f'C_{e0}')[_d0], D.stack(f'C_{e1}')[_d0]
    O0 = D.stack(f'occ_{e0}')[_d0].astype(bool) & np.isfinite(C0); O1 = D.stack(f'occ_{e1}')[_d0].astype(bool) & np.isfinite(C1)
    W1 = D.stack(f'den_{e1}')[_d0]; both = O0 & O1; c0, c1 = _k3(C0), _k3(C1); st = c0 - c1
    code = np.where(both, np.where(st == 0, c0, np.where(st > 0, 3., 4.)), np.where(O0 ^ O1, 5., np.nan))
    axT = figC.add_subplot(gsC[j + 1]); F.base_map(axT, G, rows, cols)
    F.field(axT, code, rows, cols, cmap=_LC(TCOL), norm=_BN(np.arange(-.5, 6.5), 6))
    wb = W1[both].sum(); up = W1[both & (st > 0)].sum() / wb; dn = W1[both & (st < 0)].sum() / wb
    lab_ = e0.replace('_', '–') + ' to ' + e1.replace('_', '–')
    F.letter(axT, 'bc'[j], 0, 1.0); axT.text(.06, 1.0, lab_, transform=axT.transAxes, fontsize=6.5, va='bottom')
    rec['class_transitions'][lab_] = dict(up_share_later_breeders=float(up), down_share_later_breeders=float(dn), cells_both=int(both.sum()))
figC.legend(handles=[_P(color=c, label=l) for c, l in zip(TCOL, TLAB)], loc='lower center', bbox_to_anchor=(.66, 0.0), ncol=3, frameon=False, fontsize=5)""")
R("capC = '**Extended Data Fig. 6a (panel) | Regional contribution by era.** Breeder-weighted median'",
  "capC = '**Extended Data Fig. 6 | Contribution through time.** **a**, Breeder-weighted median'")
R("+ ' Best fit; provisional (no posterior intervals).' + chr(10)\n",
  "+ ' **b**, **c**, Moves of each occupied cell among three classes of C (source, C > 1.05; at replacement; sink, C < 0.95) from 1966–1993 to 1994–2009 (b) and from 1994–2009 to 2010–2025 (c); dark gray, occupied in only one of the two eras. Moves by one or two classes are pooled. Of the later era\u2019s breeders in cells occupied in both eras, ' + '; '.join(f\"{k}: {v['up_share_later_breeders']:.0%} moved toward source and {v['down_share_later_breeders']:.0%} toward sink\" for k, v in rec['class_transitions'].items()) + '. Best fit; provisional (no posterior intervals). Albers equal-area projection; dashed outline, Great Plains.' + chr(10)\n")
R("F.save(figC, 'ed6_panel_regional_median_C', capC, a, None)", "F.save(figC, 'ed6_contribution_eras', capC, a, rec.get('class_transitions'))")
open(p, 'w', encoding='utf-8').write(s); print('ok')
