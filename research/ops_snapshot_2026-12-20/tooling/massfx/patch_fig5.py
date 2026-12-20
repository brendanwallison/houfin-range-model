import sys
p = sys.argv[1]; s = open(p).read()
def R(o, n):
    global s
    assert s.count(o) == 1, o[:70]; s = s.replace(o, n)
R("gs = fig.add_gridspec(1, 3, width_ratios=[.5, .5, 1.55], wspace=.3, left=.06, right=.995, top=.93, bottom=.13)",
  "gs = fig.add_gridspec(1, 4, width_ratios=[.5, .5, 1.45, 1.0], wspace=.22, left=.06, right=.995, top=.93, bottom=.13)")
R("cap = f\"\"\"**Fig. 4 | The release and the eastern edge.**", """# ---- c: route of colonization without the release (first year occupied east of 100 W; = ed_misc ED7b, q1.py rule)
import matplotlib.colors as mcol
lon_ = mf['lon']; NRc = D.stack('Na_norel')[0]
occN = 20 * NRc > .05; first = np.full(len(lon_), np.nan); anyo = occN.any(0); first[anyo] = np.asarray(yrs)[occN[:, anyo].argmax(0)]
first[lon_ <= -100] = np.nan
axR = fig.add_subplot(gs[3]); F.base_map(axR, G, rows, cols, bbox=F.lonlat_bbox(-104, -64, 24, 50.5))
normR = mcol.BoundaryNorm(np.arange(1951, 2027, 5), 256)
imR = F.field(axR, np.where(first >= 1951, first, np.nan), rows, cols, cmap=F.sequential(), norm=normR)
F.field(axR, np.where(first < 1951, 1., np.nan), rows, cols, cmap=mcol.ListedColormap(['#7a7a7a']))
axR.text(0, 1.02, 'c', transform=axR.transAxes, fontsize=8, fontweight='bold', va='bottom')
axR.text(.08, 1.02, 'Without the release: first year occupied', transform=axR.transAxes, fontsize=6, va='bottom')
F.cbar(fig, imR, axR.inset_axes([.52, .07, .44, .03]), '', [1955, 1975, 1995, 2015])
rec['norel_first_year_east_of_100W'] = dict(cells_occupied_after_1951=int(np.sum(first >= 1951)), cells_before_1951=int(np.sum(first < 1951)),
                                             median_first_year=float(np.nanmedian(first[first >= 1951])) if np.any(first >= 1951) else None)
cap = f\"\"\"**Fig. 6 | The release and the eastern edge.**""")
R("Dashed outline, Great Plains. Basis: {a.basis}. Albers equal-area projection, extent as Fig. 1.",
  "**c**, Route of colonization without the release: first year each cell east of 100° W holds at least 0.05 route-count breeders (20 × model density) in the replay without the 1951 release (same parameters, nothing refitted); dark grey, occupied before 1951; blank, never. Dashed outline, Great Plains. Best fit; provisional (no posterior intervals). Albers equal-area projection.")
open(p, 'w').write(s); print('patched')
