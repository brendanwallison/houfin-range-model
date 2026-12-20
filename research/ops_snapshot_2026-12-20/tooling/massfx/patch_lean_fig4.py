import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def R(o, n, c=1):
    global s
    assert s.count(o) == c, (s.count(o), o[:70]); s = s.replace(o, n)
R("fig = plt.figure(figsize=(F.W2, 150 * F.MM))\ngs = fig.add_gridspec(3, 1, height_ratios=[1.0, .95, 1.15], hspace=.22, left=.0, right=1., top=.975, bottom=.02)",
  "fig = plt.figure(figsize=(F.W2, 100 * F.MM))\ngs = fig.add_gridspec(2, 1, height_ratios=[1.0, .95], hspace=.22, left=.0, right=1., top=.97, bottom=.03)\nfigS = plt.figure(figsize=(F.W2, 72 * F.MM)); gsS = figS.add_gridspec(1, 1, left=.0, right=1., top=.9, bottom=.08)")
R("F.cbar(fig, im, fig.add_axes([.80, .695, .17, .008]), 'potential growth', [.4, .7, 1, 1.4, 1.8])",
  "F.cbar(fig, im, fig.add_axes([.80, .53, .17, .012]), 'potential growth', [.4, .7, 1, 1.4, 1.8])")
R("g_c = gs[2].subgridspec(1, 4,", "g_c = gsS[0].subgridspec(1, 4,")
R("    ax = fig.add_subplot(g_c[k]); F.base_map(ax, G, rows, cols, bbox=bbox)", "    ax = figS.add_subplot(g_c[k]); F.base_map(ax, G, rows, cols, bbox=bbox)")
R("        F.letter(ax, 'c', 0)\n        F.cbar(fig, im2,", "        F.letter(ax, 'a', 0)\n        F.cbar(figS, im2,")
R("axD = fig.add_subplot(g_c[3])", "axD = figS.add_subplot(g_c[3])")
R("axD.text(-.2, 1.13, 'd',", "axD.text(-.2, 1.13, 'b',")
R("F.save(fig, 'fig3_growth_barrier', cap, a, rec)",
  """_i = cap.index('**c**,'); _j = cap.index('**d**,')
_k = cap.index('Best fit; provisional') if 'Best fit; provisional' in cap else len(cap)
capS = ('**Supplementary Fig. | The habitable passage across the Great Plains.** **a**,' + cap[_i + 6:_j] + '**b**,' + cap[_j + 6:_k]).rstrip() + ' Best fit; provisional (no posterior intervals). Albers equal-area projection.' + chr(10)
cap = cap[:_i].rstrip() + ' ' + cap[_k:]
F.save(figS, 'S_plains_passage', capS, a, rec.get('bridge') if isinstance(rec, dict) else None)
F.save(fig, 'fig3_growth_barrier', cap, a, rec)""")
open(p, 'w', encoding='utf-8').write(s); print('patched')
