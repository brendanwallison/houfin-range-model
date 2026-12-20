import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def R(o, n, c=1):
    global s
    assert s.count(o) == c, (s.count(o), o[:70]); s = s.replace(o, n)
R("gt = fig.add_gridspec(2, 2, left=0, right=1, top=.98, bottom=.36, wspace=.03, hspace=.12)", "gt = fig.add_gridspec(2, 2, left=0, right=1, top=.955, bottom=.36, wspace=.03, hspace=.16)")
R("F.letter(ax, L, .0, .96); ax.text(.06, .965, ttl, transform=ax.transAxes, fontsize=6, va='bottom')", "F.letter(ax, L, .0, 1.0); ax.text(.06, 1.005, ttl, transform=ax.transAxes, fontsize=6, va='bottom')")
R("F.cbar(fig, im, ax.inset_axes([.62, .08, .34, .025]), 'breeders per route (log scale)', [.1, 1, 10])",
  "cb_ = F.cbar(fig, im, ax.inset_axes([.62, .08, .34, .025]), 'breeders per route (log scale)', [.1, 1, 10], ticklabels=['0.1', '1', '10']); cb_.ax.minorticks_off()")
R("F.letter(ax, 'c', .0, .96); ax.text(.06, .965,", "F.letter(ax, 'c', .0, 1.0); ax.text(.06, 1.005,")
R("F.letter(ax, 'd', .0, .96); ax.text(.06, .965,", "F.letter(ax, 'd', .0, 1.0); ax.text(.06, 1.005,")
R("loc='lower right', bbox_to_anchor=(.99, .04), frameon=False, fontsize=5.2)", "loc='lower left', bbox_to_anchor=(.0, .0), frameon=False, fontsize=5.2)")
R("    if logy:\n        ax.set_yscale('log')\n", "")
open(p, 'w', encoding='utf-8').write(s); print('patched')
