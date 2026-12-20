import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def R(o, n, c=1):
    global s
    assert s.count(o) == c, (s.count(o), o[:70]); s = s.replace(o, n)
# move panel b (full cut vs nearest-source distance) to its own SI figure; reletter c,d,e -> b,c,d
R("bx = fig.add_subplot(gt[0, 1]); rec['b'] = {}", "figB = plt.figure(figsize=(F.W1, 62 * F.MM)); bx = figB.add_subplot(111); rec['b'] = {}")
R("gt = fig.add_gridspec(1, 4, left=.07, right=.99, top=.965, bottom=.64, wspace=.42, width_ratios=[1.25, 1, 1, .95])",
  "gt = fig.add_gridspec(1, 3, left=.07, right=.99, top=.965, bottom=.64, wspace=.38, width_ratios=[1.25, 1, .95])")
R("cx = fig.add_subplot(gt[0, 2]);", "cx = fig.add_subplot(gt[0, 1]);")
R("dx_ = fig.add_subplot(gt[0, 3]);", "dx_ = fig.add_subplot(gt[0, 2]);")
R("F.letter(bx, 'b', -.3, 1.02)", "bx.legend(handles=[Line2D([], [], color=F.REG_COL[r], lw=1, label=SHORT[r]) for r in REGS] + [Line2D([], [], color=F.INK, lw=1, label='strong sources cut'), Line2D([], [], color=F.INK, lw=1, ls=(0, (3, 1.5)), label='all sources cut')], loc='lower right', frameon=False, fontsize=4.8)")
R("F.letter(cx, 'c', -.2, 1.02)", "F.letter(cx, 'b', -.2, 1.02)")
R("F.letter(dx_, 'd', -.35, 1.02)", "F.letter(dx_, 'c', -.35, 1.02)")
R("F.letter(ex, 'e', .02, .97)", "F.letter(ex, 'd', .02, .97)")
R("F.save(fig, 'ed_reach', cap, a, rec)", """_b0 = cap.index('**b**,'); _c0 = cap.index('**c**,'); _d0 = cap.index('**d**,'); _e0 = cap.index('**e**,')
capB = '**Supplementary Fig. | Sink dependence on all source exports, by distance.** ' + cap[_b0 + 7:_c0].strip() + ' Strong sources: occupied cells with Runge contribution C > 1.05 in 2010–2025; habitat sinks: occupied cells with potential growth below 1. Dotted line, mean juvenile dispersal distance. Best fit; provisional (no posterior intervals).' + chr(10)
cap = cap[:_b0] + '**b**, Breeders in habitat sinks in 2025, relative to the fitted run, when birds leaving sources from 2010 onward are removed only if they would settle more than D km from their source (solid, strong sources; dashed, all sources with C ≥ 1); grey, the sources\' own breeders. ' + '**c**,' + cap[_d0 + 6:_e0] + '**d**,' + cap[_e0 + 6:]
cap = cap.replace('Dotted lines in b, c,', 'Dotted line in b,')
F.save(figB, 'S_reach_fullcut', capB, a, rec.get('b'))
F.save(fig, 'ed_reach', cap, a, rec)""")
open(p, 'w', encoding='utf-8').write(s); print('patched')
