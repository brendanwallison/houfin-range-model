import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def R(o, n, c=1):
    global s
    assert s.count(o) == c, (s.count(o), o[:70]); s = s.replace(o, n)
R("fig = plt.figure(figsize=(F.W2, 228 * F.MM))\ngs = fig.add_gridspec(3, 1, height_ratios=[.5, .95, 1.05], hspace=.14, left=.0, right=1., top=.98, bottom=.01)",
  "fig = plt.figure(figsize=(F.W2, 158 * F.MM))\ngs = fig.add_gridspec(2, 1, height_ratios=[.5, 1.25], hspace=.12, left=.0, right=1., top=.975, bottom=.04)")
R("g_d = gs[2].subgridspec(1, 2, width_ratios=[1, .3], wspace=.0)\naxD = fig.add_subplot(g_d[0]); F.base_map(axD, G, rows, cols); axL = fig.add_subplot(g_d[1]); axL.set_axis_off()",
  "figD = plt.figure(figsize=(F.W2, 118 * F.MM)); g_d = figD.add_gridspec(1, 2, width_ratios=[1, .3], wspace=.0, left=0, right=1, top=.99, bottom=.01)\naxD = figD.add_subplot(g_d[0]); F.base_map(axD, G, rows, cols); axL = figD.add_subplot(g_d[1]); axL.set_axis_off()")
R("F.letter(axD, 'd', .02, .95)\naxD.text(.05, .955, 'The record before the survey, 1902–1950', transform=axD.transAxes, fontsize=6.5, va='bottom')\n", "")
R("F.cbar(fig, sc_,", "F.cbar(figD, sc_,")
R("F.save(fig, 'fig2_century_fit', cap, a, rec)",
  """_i = cap.index('**d**,'); _j = cap.index('Best fit; provisional', _i)
capD = '**Extended Data Fig. 3 | The record before the Breeding Bird Survey, 1902–1950.** ' + cap[_i + len('**d**, The record before the Breeding Bird Survey, 1902–1950: '):_j] + 'Best fit; provisional (no posterior intervals). Albers equal-area projection; dashed outline, Great Plains.\n'
cap = cap[:_i].rstrip() + ' Best fit; provisional (no posterior intervals). Albers equal-area projection; dashed outline, Great Plains.\n' + cap[cap.index('<!-- internal'):] if '<!-- internal' in cap else cap[:_i].rstrip() + '\n'
F.save(figD, 'ed3_presurvey', capD, a, rec.get('pre_survey'))
F.save(fig, 'fig2_century_fit', cap, a, rec)""")
open(p, 'w', encoding='utf-8').write(s); print('patched')
