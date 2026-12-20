import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def R(o, n, c=1):
    global s
    assert s.count(o) == c, (s.count(o), o[:70]); s = s.replace(o, n)
R("rowsB += [(f\"{i['code']} {F.l2_name(i)}\", 'L2', s, b) for i, s, b in cand]", "pass                                                                   # lean: Level II rows go to SI")
R("fig = plt.figure(figsize=(F.W2, 160 * F.MM))\ngs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=.12, left=.0, right=.985, top=.975, bottom=.565)\ngsb = fig.add_gridspec(1, 1, left=.255, right=.66, top=.475, bottom=.095)\ngsd = fig.add_gridspec(1, 1, left=.75, right=.985, top=.475, bottom=.095)",
  "fig = plt.figure(figsize=(F.W2, 118 * F.MM))\ngs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=.12, left=.0, right=.985, top=.975, bottom=.43)\ngsb = fig.add_gridspec(1, 1, left=.2, right=.75, top=.33, bottom=.13)\ngsd = gs[0, 1]\nfigC = plt.figure(figsize=(F.W1, 62 * F.MM))")
R("axC = fig.add_subplot(gs[0, 1]);", "axC = figC.add_subplot(111);")
R("axC.text(-.16, 1.0, 'c', transform=axC.transAxes, fontsize=8, fontweight='bold', va='bottom')", "")
R("axD = fig.add_subplot(gsd[0, 0]);", "axD = fig.add_subplot(gsd); pD = axD.get_position(); axD.set_position([pD.x0 + .09, pD.y0 + .04, pD.width - .1, pD.height - .06]);")
R("axD.text(-.3, 1.0, 'd',", "axD.text(-.3, 1.0, 'c',")
open(p, 'w', encoding='utf-8').write(s); print('patched')
