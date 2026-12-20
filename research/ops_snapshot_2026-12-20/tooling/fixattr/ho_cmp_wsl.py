# ho_cmp.py A B : withheld BBS rows, A minus B (positive = A worse), block bootstrap by blk
import sys, json, numpy as np
H='/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/heldout/'; A,B=sys.argv[1:3]
a=np.load(H+A+'_rows.npz'); b=np.load(H+B+'_rows.npz')
for k in ('yr','row','col','blk'): assert (a[k]==b[k]).all(), k
m=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_FP/cache/meta.npz',allow_pickle=True)
idx={(r,c):i for i,(r,c) in enumerate(zip(m['rows'],m['cols']))}
ci=np.array([idx.get((r,c),-1) for r,c in zip(a['row'],a['col'])]); assert (ci>=0).all()
l1=m['l1'][ci]; lat=m['lat'][ci]; l2m=json.loads(str(m['l2meta'])); l2=np.array([l2m[str(x)]['code'] if str(x) in l2m else '?' for x in m['l2'][ci]])
d=a['nll']-b['nll']; yr=a['yr']; blk=a['blk']; seen=a['seen']
ub,inv=np.unique(blk,return_inverse=True); rng=np.random.default_rng(0)
B_=rng.integers(0,len(ub),(4000,len(ub)))
def row(lab,mask):
    t=np.bincount(inv,weights=d*mask,minlength=len(ub)); bs=t[B_].sum(1)
    print(f'| {lab} | {mask.sum()} | {b["nll"][mask].sum():.1f} | {a["nll"][mask].sum():.1f} | {d[mask].sum():+.1f} | {bs.std():.1f} |')
print(f'{A} minus {B}; positive = {A} worse')
hdr='| set | rows | '+B+' | '+A+' | difference | bootstrap SE |\n|---|---|---|---|---|---|'
print('\n### Total and era'); print(hdr)
row('all',np.ones_like(d,bool))
E=[(1966,1993),(1994,2009),(2010,2020),(2021,2025)]
for y0,y1 in E: row(f'{y0}-{y1}',(yr>=y0)&(yr<=y1))
row('route seen in training',seen); row('route unseen',~seen)
print('\n### Level I region'); print(hdr)
names={9:'Great Plains',8:'Eastern Temperate Forests',5:'Northern Forests',6:'NW Forested Mtns',7:'Marine West Coast',10:'N American Deserts',11:'Mediterranean Calif',12:'S Semiarid Highlands',13:'Temperate Sierras',15:'Tropical Wet',3:'Taiga',4:'Hudson Plain',14:'Tropical Dry'}
for c in np.unique(l1): row(names.get(c,str(c)),l1==c)
gp=l1==9
for y0,y1 in E:
    print(f'\n### Great Plains by latitude, {y0}-{y1}'); print(hdr)
    t=(yr>=y0)&(yr<=y1)
    for lo,hi in [(25,32),(32,36),(36,40),(40,44),(44,48),(48,56)]:
        mk=gp&t&(lat>=lo)&(lat<hi)
        if mk.sum(): row(f'{lo}-{hi}N',mk)
    row('central belt 36-44N',gp&t&(lat>=36)&(lat<44)); row('L2 9.4 S-C semiarid prairies',t&(l2=='9.4'))
print('\n### Central belt, all years'); print(hdr)
row('GP 36-44N',gp&(lat>=36)&(lat<44)); row('L2 9.4',l2=='9.4'); row('GP outside 36-44N',gp&~((lat>=36)&(lat<44)))
