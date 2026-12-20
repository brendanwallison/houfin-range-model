import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def R(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
R("cfit, cnr = F.BLUE[5], '#eb6834'", "cfit, cnr = '#111111', '#8c8c8c'")
R("**Fig. 6 | The release and the eastern edge.** **a**,", "**Extended Data Fig. 7 | Colonization and the release.** **a**,")
R("in the fitted model (solid) and in a replay without the 1951 release (dashed;", "in the fitted model (black) and in a replay without the 1951 release (gray dashed;")
R("dark grey, occupied before 1951", "dark gray, occupied before 1951")
R("F.save(fig, 'fig5_release_edge', cap, a, rec)", "F.save(fig, 'ed7_release', cap, a, rec)")
open(p, 'w', encoding='utf-8').write(s); print('ok')
