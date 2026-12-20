import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def R(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
R("fig = plt.figure(figsize=(F.W2, 175 * F.MM))\ngt = fig.add_gridspec(1, 3, left=.07, right=.99, top=.965, bottom=.64, wspace=.38, width_ratios=[1.25, 1, .95])\ngm = fig.add_gridspec(1, 1, left=.0, right=.92, top=.56, bottom=.0)",
  "fig = plt.figure(figsize=(F.W2, 66 * F.MM))\ngt = fig.add_gridspec(1, 3, left=.07, right=.99, top=.92, bottom=.15, wspace=.38, width_ratios=[1.25, 1, .95])")
R("ex = fig.add_subplot(gm[0, 0]); F.base_map(ex, G, rows, cols)",
  "fig6 = plt.figure(figsize=(F.W2, 92 * F.MM)); g6 = fig6.add_gridspec(1, 2, width_ratios=[1.9, 1], left=.0, right=.985, top=.93, bottom=.12, wspace=.16)\nex = fig6.add_subplot(g6[0]); F.base_map(ex, G, rows, cols)")
R("F.letter(ex, 'd', .02, .97)\nF.cbar(fig, im, ex.inset_axes([1.015, .15, .018, .6]),",
  "F.letter(ex, 'a', .02, 1.0); ex.text(.07, 1.0, 'Distance to the source ancestry of habitat sinks', transform=ex.transAxes, fontsize=6.5, va='bottom')\nF.cbar(fig6, im, ex.inset_axes([.72, .06, .025, .34]),")
R("F.save(fig, 'ed8_reach', cap, a, rec)",
  """import re as _re
cap = _re.sub(r' \*\*d\*\*, Median distance of the strong-source ancestry of each occupied habitat-sink cell \(as a\)\.', '', cap).replace('Fig. 5b', 'Fig. 6b')
assert '**d**' not in cap
F.save(fig, 'ed8_reach', cap, a, rec)
# ---- Fig. 6 b: strong-source distance-limited cut
bx6 = fig6.add_subplot(g6[1]); rec6 = {}
for r in REGS:
    y6 = [JD['variants'][f'strong_D{d}'][f'habitat_sink_retained_{KEY[r]}'] for d in DS]
    bx6.plot(DS, y6, '-o', ms=2.6, lw=1.1, color=F.REG_COL[r], mec='white', mew=.3, label=SHORT[r]); rec6[r] = dict(zip(DS, y6))
bx6.axvline(YJ, color=F.MUTED, lw=.6, ls=(0, (2, 2)), zorder=0)
bx6.text(YJ + 10, .515, 'juvenile mean' + chr(10) + f'{YJ:.0f} km', fontsize=4.8, color=F.MUTED, va='bottom', ha='left')
bx6.set_xlim(0, 850); bx6.set_ylim(.5, 1.01); bx6.set_xticks([0, 200, 400, 600, 800]); bx6.set_box_aspect(1.05)
bx6.set_xlabel('Exports cut beyond D (km)'); bx6.set_ylabel('2025 habitat-sink breeders retained')
bx6.grid(axis='y', color=F.GRID, lw=.4); bx6.set_axisbelow(True); bx6.legend(loc='lower right', frameon=False, fontsize=5.0, handlelength=1.)
F.letter(bx6, 'b', -.3, 1.02); bx6.text(-.12, 1.02, 'How far the sources reach', transform=bx6.transAxes, fontsize=6.5, va='bottom')
r200 = {r: rec6[r].get(200) for r in REGS}
cap6 = ("**Fig. 6 | How far the sources reach.** Strong sources are occupied cells with Runge contribution C > 1.05 in 2010–2025; habitat sinks are occupied cells with era-mean potential growth below 1. "
        "**a**, For each occupied habitat-sink cell, the breeder-weighted median distance between its 2025 breeders and their ancestors born in strong sources ten years earlier (exact attribution: every cell's "
        "2015 population tagged and followed with the fitted per-capita rates). **b**, Breeders in habitat sinks in 2025, relative to the fitted run, when birds leaving strong sources from 2010 onward are removed "
        "only if they would settle more than D km from their source, by CEC Level I region; dashed line, mean juvenile dispersal distance of the introduced range (" + f"{YJ:.0f}" + " km). With exports beyond 200 km cut, "
        + ', '.join(f"{SHORT[r]} {r200[r]:.0%}" for r in REGS) + " of habitat-sink breeders remain. Best fit; provisional (no posterior intervals). Albers equal-area projection; dashed outline, Great Plains." + chr(10))
F.save(fig6, 'fig6_reach', cap6, a, rec6)""")
open(p, 'w', encoding='utf-8').write(s); print('ok')
