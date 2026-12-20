import sys, re
p = sys.argv[1]; L = open(p, encoding='utf-8').read().split('\n')
# drop lines 29-37 (1-based): the first-decade map
del L[28:37]
s = '\n'.join(L)
def R(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
R("fig = plt.figure(figsize=(F.W2, 68 * F.MM))", "fig = plt.figure(figsize=(F.W2 * .75, 68 * F.MM))")
R("gs = fig.add_gridspec(1, 3, width_ratios=[.9, 1.05, 1.05], left=.06, right=.995, top=.9, bottom=.14, wspace=.12)", "gs = fig.add_gridspec(1, 2, width_ratios=[.9, 1.1], left=.08, right=.995, top=.9, bottom=.14, wspace=.12)")
R("axU = fig.add_subplot(gs[2])", "axU = fig.add_subplot(gs[1])")
R("F.letter(axU, 'c', 0, 1.02)", "F.letter(axU, 'b', 0, 1.02)")
R("F.save(fig, 'ed7_no_release', cap, a, rec)", "F.save(fig, 'S_no_release_totals', cap, a, rec)")
# caption: header, drop b, reletter c->b
R("**Extended Data Fig. 7 | Colonization without the release.**", "**Supplementary Fig. | Colonization without the release: totals and unreached habitat.**")
s = re.sub(r" \*\*b\*\*, Decade in which.*?blank, never\.", "", s, flags=re.S)
R("**c**, Cells viable", "**b**, Cells viable")
open(p, 'w', encoding='utf-8').write(s); print('ok')
