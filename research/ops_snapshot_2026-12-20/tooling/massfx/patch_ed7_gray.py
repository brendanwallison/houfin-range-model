import sys
p=sys.argv[1]; s=open(p,encoding='utf-8').read()
rep=[("for lab, X, c, ls in (('fitted', A_, F.INK, '-'), ('no release, epizootic kept', B_, '#2a78d6', (0, (1, 1.2))), ('no release, no epizootic', C_, '#eb6834', (0, (4, 1.5)))):",
"ref = (A_.sum(1) * pop)[tt].mean()\nfor lab, X, c, ls in (('fitted', A_, '#111111', '-'), ('no release, epizootic kept', B_, '#3d3d3d', (0, (1, 1.2))), ('no release, no epizootic', C_, '#8c8c8c', (0, (4, 1.5)))):"),
("ax.plot(yrs[keep], v[keep] / 1e3,","ax.plot(yrs[keep], v[keep] / ref,"),
("rec[f'total_breeders_2023|{lab}'] = float(v[keep][-1])","rec[f'total_breeders_2023_rel|{lab}'] = float(v[keep][-1] / ref)"),
("ax.set_ylabel('Total breeders (thousands, route-count units)', fontsize=5.6)","ax.set_ylabel('Breeders (fitted 2010–2025 mean = 1)', fontsize=5.6)"),
("ListedColormap([F.BLUE[3], '#eb6834'])","ListedColormap(['#9ec5f4', '#1a1a1a'])"),
("Patch(color='#eb6834', label='viable, unreached'), Patch(color=F.BLUE[3], label='viable, reached anyway')","Patch(color='#1a1a1a', label='viable, unreached'), Patch(color='#9ec5f4', label='viable, reached anyway')"),
("**a**, Total breeders by year (route-count units) in the fitted run,","**a**, Total breeders by year, relative to the fitted 2010–2025 mean, in the fitted run (solid black),"),
("without the 1951 release (conjunctivitis epizootic kept), and without both","without the 1951 release (conjunctivitis epizootic kept; dark gray dotted), and without both"),
("the epizootic, to 2023 (","the epizootic (mid-gray dashed), to 2023 ("),
("({frac_un:.0%} of viable cells), and those reached anyway.","({frac_un:.0%} of viable cells; black), and those reached anyway (light blue)."),
("dark grey, occupied before 1951","dark gray, occupied before 1951"),
]
for a,b in rep:
    assert s.count(a)==1,a[:60]; s=s.replace(a,b)
open(p,'w',encoding='utf-8').write(s); print('ok')
