import sys, re
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def R(a, b):
    global s
    assert s.count(a) == 1, a[:70]; s = s.replace(a, b)
R("fig = plt.figure(figsize=(F.W2, 158 * F.MM))\ngs = fig.add_gridspec(2, 1, height_ratios=[.5, 1.25], hspace=.12, left=.0, right=1., top=.975, bottom=.04)",
  "fig = plt.figure(figsize=(F.W2, 120 * F.MM))\ngs = fig.add_gridspec(2, 1, height_ratios=[.62, 1.], hspace=.2, left=.0, right=1., top=.975, bottom=.06)")
R("g_bc = gs[1].subgridspec(1, 2, width_ratios=[1.55, 1], wspace=.2)\ng_b = g_bc[0].subgridspec(2, 2, wspace=.28, hspace=.42)",
  "g_b = gs[1].subgridspec(1, 4, wspace=.3)")
R("ax = fig.add_subplot(g_b[i // 2, i % 2]); ok = nG[k] >= 10", "ax = fig.add_subplot(g_b[0, i]); ok = nG[k] >= 10")
R("    if i % 2 == 0:\n        ax.set_ylabel('mean count per route', fontsize=5.3)", "    if i == 0:\n        ax.set_ylabel('mean count per route', fontsize=5.3)")
# drop panel c block (axC ... legend)
i0 = s.index("axC = fig.add_subplot(g_bc[1])"); i1 = s.index("# ---- d: the pre-survey record")
s = s[:i0] + s[i1:]
R("F.save(fig, 'old_fig3_century_fit', cap, a, rec)", "F.save(fig, 'S_century_level1', cap, a, rec)")
R('cap = f"""**Fig. 3 | The model reproduces a century of records.** **a**,', 'cap = f"""**Supplementary Fig. | A century of breeders and the Level I survey record.** **a**,')
R("Region-years with fewer than 10 routes are omitted. **c**,", "Region-years with fewer than 10 routes are omitted; the survey did not run in 2020. **c**,")
# remove the c text (establishment) from the caption: from '**c**,' up to '**d**,'
s = re.sub(r" \*\*c\*\*, Establishment of the introduced eastern population.*?\(mean absolute difference \{mm\} years\)\. ", " ", s, flags=re.S)
open(p, 'w', encoding='utf-8').write(s); print('ok')
