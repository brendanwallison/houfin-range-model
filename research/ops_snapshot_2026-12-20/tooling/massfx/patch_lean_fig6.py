import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def R(o, n, c=1):
    global s
    assert s.count(o) == c, (s.count(o), o[:70]); s = s.replace(o, n)
R("gs = fig.add_gridspec(1, 4, width_ratios=[.5, .5, 1.45, 1.0], wspace=.22, left=.06, right=.995, top=.93, bottom=.13)",
  "gs = fig.add_gridspec(1, 3, width_ratios=[.5, .5, 1.55], wspace=.3, left=.06, right=.995, top=.93, bottom=.13)")
i = s.index('# ---- c: route of colonization without the release'); j = s.index('cap = f"""**Fig. 6')
s = s[:i] + s[j:]
i = s.index('**c**, Route of colonization without the release'); j = s.index('Dashed outline, Great Plains.', i)
s = s[:i] + s[j:]
open(p, 'w', encoding='utf-8').write(s); print('patched')
