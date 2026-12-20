import sys
p = sys.argv[1]; s = open(p).read()
def R(o, n):
    global s
    assert s.count(o) == 1, o[:70]; s = s.replace(o, n)
R("ax = fig.add_subplot(gs[j]); sel = yrs >= 1940", "ax = fig.add_subplot(gs[j]); sel = (yrs >= 1940) & (yrs <= 2023)")
R("ax.set_title(nm, fontsize=6, loc='left', pad=2)", "ax.set_title({'Eastern Temperate Forests': 'Eastern forests'}.get(nm, nm), fontsize=6, loc='left', pad=2, color=F.REG_COL.get(nm, F.INK))")
R("normR = mcol.BoundaryNorm(np.arange(1951, 2027, 5), 256)\nimR = F.field(axR, np.where(first >= 1951, first, np.nan), rows, cols, cmap=F.sequential(), norm=normR)",
  "BR = [1951, 1961, 1971, 1981, 1991, 2001, 2011, 2026]\ncmR = mcol.ListedColormap(plt.get_cmap('viridis')(np.linspace(.08, .95, len(BR) - 1)))\nnormR = mcol.BoundaryNorm(BR, cmR.N)\nimR = F.field(axR, np.where(first >= 1951, first, np.nan), rows, cols, cmap=cmR, norm=normR)")
R("cbR = F.cbar(fig, imR, axR.inset_axes([.40, .07, .56, .03]), '', [1956, 1986, 2016], ticklabels=['1955', '1985', '2015']); cbR.ax.minorticks_off()",
  "cbR = F.cbar(fig, imR, axR.inset_axes([.30, .07, .66, .03]), '', [(a_ + b_) / 2 for a_, b_ in zip(BR[:-1], BR[1:])], ticklabels=['1951–\n60', '61–\n70', '71–\n80', '81–\n90', '91–\n2000', '01–\n10', '11–\n25']); cbR.ax.minorticks_off(); cbR.ax.tick_params(labelsize=4.3)")
R("each scaled to the fitted 2010–2025 mean of the region.", "each scaled to the fitted 2010–2025 mean of the region, shown to 2023 (2024 and 2025 are omitted: the habitat embedding changes 1.5–2.3 times its usual yearly amount there while every input changes less than usual, an end effect of the embedding, not habitat change).")
R("first year each cell east of 100° W holds", "decade in which each cell east of 100° W first holds")
open(p, 'w').write(s); print('patched')
