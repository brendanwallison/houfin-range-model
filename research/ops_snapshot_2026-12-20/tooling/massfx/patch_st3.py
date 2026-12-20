import os
D = os.path.dirname(os.path.abspath(__file__)); s = open(f'{D}/sink_table2.py').read()
a = "    end = closed_persist(viable_occ, y0, y1); persists = end >= n50\n"
assert a in s
s = s.replace(a, "    end0 = closed_persist(viable_occ, y0, y1)  # v2 design: closed from the ERA START (cells empty then never fill)\n"
 "    st0 = NA[int(np.searchsorted(yrs, y0)) - 1]; f0 = viable_occ & (end0 < n50)\n"
 "    log(e, 'era-start design: fails', int(f0.sum()), 'of which below n50 at era start', int((f0 & (st0 < n50)).sum()))\n"
 "    end = closed_persist(viable_occ, y1, y1); persists = end >= n50  # v3: closed from the era's FINAL-year state, EXT yr at final-year conditions\n")
s = s.replace("sink_table_v2.json", "sink_table_v3.json").replace("sink_table_classes_v2.npz", "sink_table_classes_v3.npz")
open(f'{D}/sink_table3.py', 'w').write(s); print('ok')
