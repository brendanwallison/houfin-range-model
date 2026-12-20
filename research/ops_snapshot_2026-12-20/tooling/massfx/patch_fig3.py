import sys
p = sys.argv[1]; s = open(p).read()
def R(o, n):
    global s
    assert s.count(o) == 1, o[:70]; s = s.replace(o, n)
R("axA = fig.add_subplot(gs[0]);", "YEND = 2023; keep = np.asarray(yrs) <= YEND                         # 2024-25 trimmed: end effect of the habitat encoder (ledger)\naxA = fig.add_subplot(gs[0]);")
R("        axA.fill_between(yrs, lo, hi, color=F.REG_COL[nm], alpha=.25, lw=0)", "        axA.fill_between(np.asarray(yrs)[keep], lo[keep], hi[keep], color=F.REG_COL[nm], alpha=.25, lw=0)")
R("    axA.plot(yrs, md, color=F.REG_COL[nm], lw=1.1, label=nm)", "    axA.plot(np.asarray(yrs)[keep], np.asarray(md)[keep], color=F.REG_COL[nm], lw=1.1, label=nm)")
R("axA.set_xlim(1902, 2025);", "axA.set_xlim(1902, 2025);")
R("Great Plains, Eastern Temperate Forests and the West, 1902–2025. Shading marks 1902–1950;",
  "Great Plains, Eastern Temperate Forests and the West, 1902–2023 (2024 and 2025 are omitted: the habitat embedding changes 1.5–2.3 times its usual yearly amount there while every input changes less than usual, an end effect of the embedding, not habitat change). Shading marks 1902–1950;")
R("**Fig. 2 | The early Great Plains", "**Fig. 4 | The early Great Plains")
open(p, 'w').write(s); print('patched')
