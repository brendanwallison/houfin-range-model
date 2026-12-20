import sys
p = sys.argv[1]; s = open(p).read()
def R(o, n):
    global s
    assert s.count(o) == 1, o[:70]; s = s.replace(o, n)
R("REGS = [k for k in (9, 8, 6, 10, 11, 7, 5, 12, 13) if ntr[k] >= 300]\nREP = D.stack('bbs_rep'); REP = REP.reshape(-1, *REP.shape[-2:]); MEAN = D.stack('bbs_mean')",
"""REP0 = D.stack('bbs_rep'); REP0 = REP0.reshape(-1, *REP0.shape[-2:]); MEAN0 = D.stack('bbs_mean')
GROUPS = [('Great Plains', [9]), ('Eastern Temperate Forests', [8]), ('West', [6, 7, 10, 11, 12, 13]), ('Northern Forests', [5])]


def pool(arr, ks):                                                       # route-year-weighted pooling of regional means
    w = nobs[ks].astype(float); return (arr[..., ks, :] * w).sum(-2) / np.maximum(w.sum(0), 1)


obsG = np.stack([pool(obs, ks) for _, ks in GROUPS]); nG = np.stack([nobs[ks].sum(0) for _, ks in GROUPS])
REP = np.stack([pool(REP0, ks) for _, ks in GROUPS], 1); MEAN = np.stack([pool(MEAN0, ks) for _, ks in GROUPS], 1)
REGS = list(range(len(GROUPS)))""")
R("""           bbs_coverage_90pc={L1N[k]: float(np.mean([(np.quantile(REP[:, k, j], .05) <= obs[k, j] <= np.quantile(REP[:, k, j], .95))
                                                     for j in range(len(by)) if nobs[k, j] >= 10])) for k in REGS})""",
"""           bbs_coverage_90pc={GROUPS[k][0]: float(np.mean([(np.quantile(REP[:, k, j], .05) <= obsG[k, j] <= np.quantile(REP[:, k, j], .95))
                                                          for j in range(len(by)) if nG[k, j] >= 10])) for k in REGS})""")
R("fig = plt.figure(figsize=(F.W2, 158 * F.MM))\ngs = fig.add_gridspec(2, 1, height_ratios=[.5, 1.25], hspace=.12, left=.0, right=1., top=.975, bottom=.04)",
  "fig = plt.figure(figsize=(F.W2, 228 * F.MM))\ngs = fig.add_gridspec(3, 1, height_ratios=[.5, .95, 1.05], hspace=.14, left=.0, right=1., top=.98, bottom=.01)")
R("g_b = g_bc[0].subgridspec(int(np.ceil(len(REGS) / 3)), 3, wspace=.28, hspace=.42)", "g_b = g_bc[0].subgridspec(2, 2, wspace=.28, hspace=.42)")
R("    ax = fig.add_subplot(g_b[i // 3, i % 3]); ok = nobs[k] >= 10", "    ax = fig.add_subplot(g_b[i // 2, i % 2]); ok = nG[k] >= 10")
R("    ax.plot(by[ok], obs[k][ok], 'o', ms=1.3, color=F.INK, mew=0, label='observed')\n    ax.set_title(L1N[k], fontsize=5.5, pad=1.5, loc='left')",
  "    ax.plot(by[ok], obsG[k][ok], 'o', ms=1.3, color=F.INK, mew=0, label='observed')\n    ax.set_title(GROUPS[k][0], fontsize=5.5, pad=1.5, loc='left', color=F.REG_COL.get(GROUPS[k][0], F.INK))")
R("    if i % 3 == 0:", "    if i % 2 == 0:")
# panel d
R("om = F.fmt(off_d, 1); mm = F.fmt(mae_d, 1)", """# ---- d: the pre-survey record, 1902-1950
INIT = F.ROOT.parent / 'FINALFIG' / 'tacc' / 'inits'
yy = np.asarray(yrs); e50 = (yy >= 1902) & (yy <= 1950)
mated = D.stack('mated')[0].astype(float) if 'mated' in D._z[0] else None
occ50 = (mated[e50] >= .5).mean(0) >= .5
den50 = D.stack('den_1902_1950')[0]
cx_ = lambda c: F.X0 + (cols[c] + .5) * F.RES; cy_ = lambda c: F.Y0 - (rows[c] + .5) * F.RES
axD = fig.add_subplot(gs[2]); F.base_map(axD, G, rows, cols)
F.field(axD, np.where(occ50, 1., np.nan), rows, cols, cmap=LinearSegmentedColormap.from_list('o', [F.BLUE[1], F.BLUE[1]]), vmin=0, vmax=1)
F.outline_cells(axD, F.to_grid(occ50.astype(float), rows, cols) > .5, color=F.BLUE[5], lw=.7)
ra = np.load(INIT / 'range_absence_oor150.npz'); kk = yy[ra['t']] <= 1950
lidx = -np.ones(67 * 112, int); lidx[rows * 112 + cols] = np.arange(len(rows))
rac = np.unique(lidx[ra['row'][kk] * 112 + ra['col'][kk]]); rac = rac[rac >= 0]
axD.scatter(cx_(rac), cy_(rac), s=1.2, marker='s', color='#b9b8b0', lw=0, zorder=2, label='historical range absence')
sp = np.load(INIT / 'specimens_oor150.npz'); spc = np.unique(sp['cell'][sp['y'] > 0])
axD.scatter(cx_(spc), cy_(spc), s=5, marker='o', facecolor='none', edgecolor=F.INK, lw=.5, zorder=6, label='museum specimen (1900s–1940s)')
cb_ = np.load(INIT / 'cbc_early_oor150.npz'); kP = 0.43724203275856455; scale = float(D.scal('pop_scalar')[0])
pos = (cb_['cbc_count'] > 0) & (yy[cb_['cbc_t']] <= 1950); j = np.flatnonzero(pos); tc = cb_['cbc_t'][j]; ci = cb_['cbc_circle'][j]
srcI, wl, ws = cb_['cbc_source_idx'], cb_['cbc_w_local'], cb_['cbc_w_seasonal']
s_ = np.maximum(srcI[ci], 0); ww = np.where(srcI[ci] >= 0, np.maximum(wl[ci], ws[ci]), 0.)
main = s_[np.arange(len(s_)), np.argmax(wl[ci], 1)]
Nn = (D._z[0]['Na'].astype(float) + D._z[0]['Nj'].astype(float)) * scale
Pd = -np.expm1(-kP * np.log1p(np.sum(Nn[tc[:, None], s_] * ww, axis=1) / kP))
mc = np.unique(main); minP = np.array([Pd[main == c].min() for c in mc])
cmP = LinearSegmentedColormap.from_list('pd', [F.RED[4], '#f2c14e', F.BLUE[4]])
sc_ = axD.scatter(cx_(mc), cy_(mc), s=9, marker='^', c=minP, cmap=cmP, vmin=0, vmax=1, edgecolor='white', lw=.25, zorder=7)
F.letter(axD, 'd', .02, .95)
axD.text(.05, .955, 'The record before the survey, 1902–1950', transform=axD.transAxes, fontsize=6.5, va='bottom')
F.cbar(fig, sc_, axD.inset_axes([.66, .1, .25, .022]), 'Christmas Bird Count presence: model P(detect), lowest per cell', [0, .5, 1])
axD.legend(handles=[Line2D([], [], marker='s', ls='', color=F.BLUE[1], mec=F.BLUE[5], mew=.6, ms=5, label='fitted occupied range, 1902–1950'),
                    Line2D([], [], marker='s', ls='', color='#b9b8b0', ms=3, label='historical range absence'),
                    Line2D([], [], marker='o', ls='', mfc='none', mec=F.INK, mew=.5, ms=3, label='museum specimen'),
                    Line2D([], [], marker='^', ls='', color=F.BLUE[4], ms=3.5, label='Christmas Bird Count presence')],
           loc='lower left', bbox_to_anchor=(.02, .05), frameon=False, fontsize=5.2)
rec['pre_survey'] = dict(occupied_cells_1902_1950=int(occ50.sum()), specimen_cells=int(len(spc)), cbc_presence_cells=int(len(mc)),
                         cbc_presences=int(len(Pd)), cbc_cells_minP_lt_05=int((minP < .05).sum()), range_absence_cells=int(len(rac)),
                         specimen_cells_outside_fitted_range=int((~occ50[spc]).sum()), cbc_cells_outside_fitted_range=int((~occ50[mc]).sum()),
                         range_absence_cells_inside_fitted_range=int(occ50[rac].sum()))
om = F.fmt(off_d, 1); mm = F.fmt(mae_d, 1)""")
R("**b**, Breeding Bird Survey counts by CEC Level I ecoregion, 1966–{int(by.max())}:",
  "**b**, Breeding Bird Survey counts in the Great Plains, the Eastern Temperate Forests, the West (the six western CEC Level I ecoregions pooled, weighted by route-years) and the Northern Forests, 1966–{int(by.max())}:")
R(" Ecoregions with at least 300 training route-years are shown; region-years with fewer than 10 routes are omitted.", " Region-years with fewer than 10 routes are omitted.")
R("Basis: {a.basis}. Albers equal-area projection, extent as Fig. 1.",
  """**d**, The record before the Breeding Bird Survey, 1902–1950: blue, cells the fitted model occupies (mated fraction at least 0.5 in at least half the years), outlined; open circles, cells with museum specimens (1900s–1940s); triangles, cells with Christmas Bird Count presences, coloured by the model's lowest probability of detecting at least one bird there (as Extended Data Fig. 3); grey squares, cells outside historical range maps (range absences used in the fit). {rec['pre_survey']['specimen_cells_outside_fitted_range']} of {rec['pre_survey']['specimen_cells']} specimen cells and {rec['pre_survey']['cbc_cells_outside_fitted_range']} of {rec['pre_survey']['cbc_presence_cells']} Christmas Bird Count cells lie outside the fitted range; {rec['pre_survey']['range_absence_cells_inside_fitted_range']} of {rec['pre_survey']['range_absence_cells']} range-absence cells lie inside it. Best fit; provisional (no posterior intervals). Albers equal-area projection; dashed outline, Great Plains.""")
R("**Fig. 5 | The model reproduces a century of records.**", "**Fig. 3 | The model reproduces a century of records.**")
open(p, 'w').write(s); print('patched')
