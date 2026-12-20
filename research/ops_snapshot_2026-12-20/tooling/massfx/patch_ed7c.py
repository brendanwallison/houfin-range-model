import sys
p = sys.argv[1]; L = open(p, encoding='utf-8').read().split(chr(10))
i = [j for j, l in enumerate(L) if l.startswith('cbR = F.cbar(')][0]
L[i] = ("cbR = F.cbar(fig, imR, axR.inset_axes([.30, .07, .66, .03]), 'first decade occupied', BR, "
        "ticklabels=['1951', '61', '71', '81', '91', '2001', '11', '25']); cbR.ax.minorticks_off(); cbR.ax.tick_params(labelsize=4.5)")
s = chr(10).join(L)
a = 'dark gray, occupied before 1951'
assert s.count(a) == 1
s = s.replace(a, 'dark gray, occupied before 1951 (the eastern edge of the native range in south Texas, east of 100° W)')
open(p, 'w', encoding='utf-8').write(s); print('ok')
