import sys
p = sys.argv[1]; s = open(p).read()
def R(o, n):
    global s
    assert s.count(o) == 1, o[:70]; s = s.replace(o, n)
# layout: map + side column for legend and colorbar
R("axD = fig.add_subplot(gs[2]); F.base_map(axD, G, rows, cols)",
  "g_d = gs[2].subgridspec(1, 2, width_ratios=[1, .3], wspace=.0)\naxD = fig.add_subplot(g_d[0]); F.base_map(axD, G, rows, cols); axL = fig.add_subplot(g_d[1]); axL.set_axis_off()")
# specimen effort without House Finch (faint fill) and CBC circle-years without House Finch (grey dots)
R("sp = np.load(INIT / 'specimens_oor150.npz'); spc = np.unique(sp['cell'][sp['y'] > 0])",
  """sp = np.load(INIT / 'specimens_oor150.npz'); spc = np.unique(sp['cell'][sp['y'] > 0])
eff = np.zeros(len(rows), bool); eff[np.unique(sp['cell'][sp['E'] > 0])] = True; eff[spc] = False      # effort, no House Finch specimen
F.field(axD, np.where(eff & ~occ50, 1., np.nan), rows, cols, cmap=LinearSegmentedColormap.from_list('e', ['#cfcdc4', '#cfcdc4']), vmin=0, vmax=1, alpha=.8)""")
R("pos = (cb_['cbc_count'] > 0) & (yy[cb_['cbc_t']] <= 1950);",
  """neg = (cb_['cbc_count'] == 0) & (yy[cb_['cbc_t']] <= 1950); jn = np.flatnonzero(neg); cin = cb_['cbc_circle'][jn]
sn_ = np.maximum(cb_['cbc_source_idx'][cin], 0); mainN = sn_[np.arange(len(sn_)), np.argmax(cb_['cbc_w_local'][cin], 1)]
mcN = np.unique(mainN)
pos = (cb_['cbc_count'] > 0) & (yy[cb_['cbc_t']] <= 1950);""")
R("mc = np.unique(main); minP = np.array([Pd[main == c].min() for c in mc])",
  """mc = np.unique(main); minP = np.array([Pd[main == c].min() for c in mc])
mcN = np.setdiff1d(mcN, mc)                                              # cells whose circles never recorded the species by 1950
axD.scatter(cx_(mcN), cy_(mcN), s=2.2, marker='o', color='#8d8b83', lw=0, zorder=6)""")
R("F.cbar(fig, sc_, axD.inset_axes([.70, .36, .22, .02]), 'Christmas Bird Count presence:' + chr(10) + 'model P(detect), lowest per cell', [0, .5, 1])",
  "F.cbar(fig, sc_, axL.inset_axes([.05, .18, .8, .035]), 'Christmas Bird Count presence:' + chr(10) + 'model P(detect), lowest per cell', [0, .5, 1])")
R("""axD.legend(handles=[Line2D([], [], marker='s', ls='', color=F.BLUE[1], mec=F.BLUE[5], mew=.6, ms=5, label='fitted occupied range, 1902–1950'),
                    Line2D([], [], marker='s', ls='', color='#b9b8b0', ms=3, label='historical range absence'),
                    Line2D([], [], marker='o', ls='', mfc='none', mec=F.INK, mew=.5, ms=3, label='museum specimen'),
                    Line2D([], [], marker='^', ls='', color=F.BLUE[4], ms=3.5, label='Christmas Bird Count presence')],
           loc='upper left', bbox_to_anchor=(.69, .68), frameon=False, fontsize=5.2)""",
"""axL.legend(handles=[Line2D([], [], marker='s', ls='', color=F.BLUE[1], mec=F.BLUE[5], mew=.6, ms=5, label='fitted occupied range'),
                    Line2D([], [], marker='o', ls='', mfc='none', mec=F.INK, mew=.5, ms=3, label='museum specimen of House Finch'),
                    Line2D([], [], marker='^', ls='', color=F.BLUE[4], ms=3.5, label='Christmas Bird Count: House Finch'),
                    Line2D([], [], marker='s', ls='', color='#cfcdc4', ms=4, label='specimen effort, no House Finch'),
                    Line2D([], [], marker='o', ls='', color='#8d8b83', ms=1.8, label='Christmas Bird Count: none recorded'),
                    Line2D([], [], marker='s', ls='', color='#b9b8b0', ms=2.5, label='range absence used in the fit')],
           loc='upper left', bbox_to_anchor=(.0, .92), frameon=False, fontsize=5.2, title='1902–1950', title_fontsize=5.5, alignment='left')""")
R("range_absence_cells_inside_fitted_range=int(occ50[rac].sum()))",
  "range_absence_cells_inside_fitted_range=int(occ50[rac].sum()), cbc_none_cells=int(len(mcN)), cbc_none_cells_inside_fitted_range=int(occ50[mcN].sum()),\n                         specimen_effort_no_finch_cells=int(eff.sum()), specimen_effort_no_finch_inside_fitted_range=int((eff & occ50).sum()))")
# band wording
R("label='predictive 90%')", "label='predictive band (best fit, 20 replicates)')")
R("band, 90% predictive interval of the regional mean from {REP.shape[0]} replicates drawing route effects and negative-binomial count noise for every observed route-year.",
  "band, 5–95% range of the regional mean over {REP.shape[0]} replicates at the best fit, drawing route effects and negative-binomial count noise for every observed route-year (parameter uncertainty not included).")
R("grey squares, cells outside historical range maps (range absences used in the fit).",
  "grey squares, absences used in the fit (cells at least 150 km outside historical range maps); light grey fill, cells with museum bird-specimen effort but no House Finch specimen; grey dots, cells whose Christmas Bird Count circles recorded no House Finch in any count to 1950. The last two are effort without detections and are not absences in the fit.")
R("F.save(fig, 'fig2_century_fit', cap, a, rec)",
  "cap = cap.rstrip() + chr(10) + '<!-- internal: b band coverage of the observed regional means (share of region-years inside the 5-95% band): ' + ', '.join(f'{k} {v:.2f}' for k, v in rec['bbs_coverage_90pc'].items()) + '. Below nominal because the band has no parameter uncertainty; replace with the posterior predictive band. -->' + chr(10)" + chr(10) + "F.save(fig, 'fig2_century_fit', cap, a, rec)")
open(p, 'w').write(s); print('patched')
