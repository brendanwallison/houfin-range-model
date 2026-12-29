# marg_named.py (12-29): per-coordinate particle SD / flow SD with site names (sorted-site layout of 395 model coords + 20 tail), grouped by site
import numpy as np, sys
V='/mnt/e/Datasets/houfin/grid54/sandbox/VI_4FN/'
R=np.load(V+'4FN_smcref_flowmean.npz',allow_pickle=True); I=np.load(V+'4FN_flowmean_init.npz',allow_pickle=True)
nm=[str(n) for n in R['names']]; lab=[]
for n in nm: lab += [n]*int(np.size(I[n]))
tail=415-len(lab); lab += ['tail(data nuisance)']*tail
X=np.concatenate([np.load(V+d+'/draws.npz')['x'] for d in ['4fnc_flow2_s1','4fnc_flow2_s2']]); fs=X.std(0); fm=X.mean(0)
print('model coords', 415-tail, 'tail', tail)
zs=[np.load(f) for f in sys.argv[1:]]
for f,z in zip(sys.argv[1:],zs):
    r=z['x'].std(0)/fs; print(f.split('/')[-1], 'b %.3f'%float(z['b']))
    G={}
    for i,l in enumerate(lab): G.setdefault(l,[]).append(i)
    rows=[]
    for l,ix in G.items():
        rr=r[ix]; sh=(z['x'][:,ix].mean(0)-fm[ix])/fs[ix]; rows.append((np.median(rr),l,len(ix),rr.max(),np.abs(sh).max()))
    for m,l,n,mx,shm in sorted(rows,reverse=True)[:14]: print(f'   {l:28s} n={n:3d} SD ratio median {m:.2f} max {mx:.2f} | max |mean shift| {shm:.2f} flow-SD')
    big=np.where(r>1.2)[0]; print('   coords >1.2 by site:', {l:int(sum(lab[i]==l for i in big)) for l in sorted(set(lab[i] for i in big))})
