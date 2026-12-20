# ho_unseen.py A B : unseen-route withheld rows only, region x era, A minus B (positive = A worse), block bootstrap
import sys, numpy as np
H='/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/heldout/'; A,B=sys.argv[1:3]
a=np.load(H+A+'_rows.npz'); b=np.load(H+B+'_rows.npz')
for k in ('yr','row','col','blk','seen'): assert (a[k]==b[k]).all(), k
m=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_FP/cache/meta.npz',allow_pickle=True)
idx={(r,c):i for i,(r,c) in enumerate(zip(m['rows'],m['cols']))}; ci=np.array([idx[(r,c)] for r,c in zip(a['row'],a['col'])]); l1=m['l1'][ci]
d=a['nll']-b['nll']; yr=a['yr']; un=~a['seen']; ub,inv=np.unique(a['blk'],return_inverse=True); B_=np.random.default_rng(0).integers(0,len(ub),(4000,len(ub)))
def cell(mk):
    mk=mk&un
    if mk.sum()==0: return '-'
    t=np.bincount(inv,weights=d*mk,minlength=len(ub)); return f'{d[mk].sum():+.1f} ({t[B_].sum(1).std():.1f}, n {mk.sum()})'
R={'Great Plains':l1==9,'Eastern Temperate Forests':l1==8,'Northern Forests':l1==5,'NW Forested Mtns':l1==6,'Marine West Coast':l1==7,'N American Deserts':l1==10,'Mediterranean Calif':l1==11,'all':np.ones_like(un)}
E=[(1966,1993),(1994,2009),(2010,2020),(2021,2025),(1966,2025)]
print(f'{A} minus {B}, routes unseen in training only; positive = {A} worse; cell = difference (SE, rows)')
print('| region | '+' | '.join(f'{y0}-{y1}' for y0,y1 in E)+' |'); print('|---|'+'---|'*len(E))
for r,mk in R.items(): print(f'| {r} | '+' | '.join(cell(mk&(yr>=y0)&(yr<=y1)) for y0,y1 in E)+' |')
