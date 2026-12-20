import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def R(o, n, c=1):
    global s
    assert s.count(o) == c, (s.count(o), o[:70]); s = s.replace(o, n)
R("mk = ['o', 's', 'D']; cols3 = ['#2a78d6', '#eb6834', '#1baf7a'];", "mk = ['o', 's', 'D']; cols3 = ['#0b0b0b', '#0b0b0b', '#77756f']; MFC = ['#0b0b0b', 'white', '#77756f'];")
R("axB.plot(md, ypos[i] + off[k], mk[k], ms=2.8, color=cols3[k], mec='white', mew=.3)", "axB.plot(md, ypos[i] + off[k], mk[k], ms=3.0, color=cols3[k], mfc=MFC[k], mec=cols3[k], mew=.6)")
R("axB.set_xlim(0, .8)", "axB.set_xlim(0, .6)")
R("axB.text(-.37, 1.0, 'b',", "axB.text(-.37, 1.0, 'c',")
R("Line2D([], [], color=c, marker=m_, ms=3, lw=.9, label=l[0]) for c, m_, l in zip(cols3, mk, CLASSES)]", "Line2D([], [], color=c, marker=m_, mfc=f_, mec=c, mew=.6, ms=3.2, lw=0, label=l[0]) for c, m_, f_, l in zip(cols3, mk, MFC, CLASSES)]")
R("axD.text(-.3, 1.0, 'c',", "axD.text(-.3, 1.0, 'b',")
# caption: reorder b (shares) and c (reach)
R("cap = cap.replace('Rows are CEC Level I regions", """_b0 = cap.index('**b**,'); _c1 = cap.index('**c**,'); _w0 = cap.index('West, CEC Level I')
cap = cap[:_b0] + '**b**,' + cap[_c1 + 6:_w0].rstrip() + ' **c**,' + cap[_b0 + 6:_c1].rstrip() + ' ' + cap[_w0:]
cap = cap.replace('Rows are CEC Level I regions""")
R("'Occupied for d:', 'Occupied for c:'", "'Occupied for d:', 'Occupied for b:'")
open(p, 'w', encoding='utf-8').write(s); print('patched')
