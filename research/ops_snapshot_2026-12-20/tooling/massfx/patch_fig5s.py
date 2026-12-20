import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def R(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
R("fig = plt.figure(figsize=(F.W2, 100 * F.MM))\ngs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1], left=.0, right=.985, top=.93, bottom=.16, wspace=.42)",
  "fig = plt.figure(figsize=(F.W2, 100 * F.MM))\ngs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1], left=.0, right=.985, top=.93, bottom=.2, wspace=.06)")
R("k = ax.inset_axes([.8, .06, .17, .17])", "k = ax.inset_axes([.1, -.25, .3, .17])")
R("k.set_xticklabels(['source', 'viable\nsink', 'habitat\nsink'], fontsize=4.6)", "k.set_xticklabels(['source', 'sink, viable\nhabitat', 'habitat\nsink'], fontsize=4.6)")
R("k.set_title('breeder density', fontsize=4.6, pad=2)", "k.set_ylabel('breeder\ndensity', fontsize=4.6, labelpad=2, rotation=0, ha='right', va='center')")
R("ai = ax.inset_axes([.0, .0, .34, .34])", "ai = ax.inset_axes([.73, -.02, .27, .34])")
R("ax.add_patch(Rectangle((bb[0], bb[2]), bb[1] - bb[0], bb[3] - bb[2], fill=False, ec='#303030', lw=.5, zorder=6))",
  "ax.add_patch(Rectangle((bb[0], bb[1]), bb[2] - bb[0], bb[3] - bb[1], fill=False, ec='#303030', lw=.6, zorder=6))")
R("axB.set_yticks(range(len(REG))); axB.set_yticklabels([lab[n] for n, _ in REG], fontsize=5.6); axB.invert_yaxis()",
  "axB.set_yticks([]); axB.set_ylim(len(REG) - .5, -.9)\nfor i, (nm, _) in enumerate(REG):\n    axB.text(0, i - .36, nm, fontsize=5.6, va='bottom', ha='left', color=F.INK)")
R("F.letter(axB, 'b', -.5, 1.0)\nfig.legend(handles=[Rectangle((0, 0), 1, 1, color=c, label=l) for c, l in zip(CCOL, CLS)], loc='lower center', bbox_to_anchor=(.5, 0.0), ncol=3, frameon=False, fontsize=5.2)",
  "F.letter(axB, 'b', -.06, 1.0)")
open(p, 'w', encoding='utf-8').write(s); print('ok')
