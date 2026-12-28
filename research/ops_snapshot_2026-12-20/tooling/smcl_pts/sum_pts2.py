# sum_pts.py (12-27): Plains sink shares across sampler particles (stage 17) vs the leader; denominators side by side (land / occupied / breeders).
import re, glob, sys, numpy as np; TAG=sys.argv[1] if len(sys.argv)>1 else 's17'
O='/mnt/e/Datasets/houfin/grid54/sandbox/VI_4FN/pts/'; F='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
rows=[int(x) for x in open(O+('rows.txt' if TAG=='s17' else f'rows_{TAG}.txt')).read().split()[1:]]; even=set(range(0,128,4))
def sinks(md):
    t=open(md,encoding='utf-8').read().split('## Great Plains: habitat sinks')[1].split('\n## ')[0]; S={}
    for l in t.splitlines():
        c=[y.strip() for y in l.split('|')]
        if len(c)>11 and re.match(r'\d{4}-\d{4}',c[1]): S[c[1]]=(float(c[2]),float(c[4]),float(c[6]),float(c[8]))
    return S
L=sinks('/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_4FNC_F_gpu/seg2.md')
P={}; A={}; OBJ={}
for r in rows:
    md=O+f'pt_{TAG}_p{r:03d}.md'
    try: P[r]=sinks(md); z=np.load(F+f'ro_pt_{TAG}_p{r:03d}.npz'); A[r]=float(np.ravel(z['s__alpha_j'])[0]); OBJ[r]=float(z['objective'])
    except Exception as e: print('missing', r, e)
ev=[r for r in P if r in even]; low=[r for r in P if r not in even]
print(f'particles read: {len(ev)} evenly spaced + {len(low)} lowest-alpha_j probes; objective vs leader 209079.7: median {np.median([OBJ[r] for r in ev])-209079.7:+.0f}, range {min(OBJ[r] for r in ev)-209079.7:+.0f} to {max(OBJ[r] for r in ev)-209079.7:+.0f}')
print(f'alpha_j (evenly spaced): mean {np.mean([A[r] for r in ev]):.3f} SD {np.std([A[r] for r in ev]):.3f}; probes: '+', '.join(f'{A[r]:.3f}' for r in low))
lab=['occupied sinks / land','sinks / occupied','sinks / breeders','suitable unoccupied / land']
for era in ['1951-1965','1966-1993','1994-2009','2010-2025']:
    print(f'\n{era}')
    for j,nm in enumerate(lab):
        v=np.array([P[r][era][j] for r in ev]); a=np.array([A[r] for r in ev]); c=np.corrcoef(a,v)[0,1] if v.std()>0 else float('nan')
        print(f'  {nm:28s} leader {L[era][j]:5.1f} | particles mean {v.mean():5.1f} SD {v.std():4.1f} 5-95% {np.percentile(v,5):5.1f}-{np.percentile(v,95):5.1f} min {v.min():5.1f} max {v.max():5.1f} | corr w/ alpha_j {c:+.2f} | low probes '+' '.join(f'{P[r][era][j]:.1f}' for r in low))
