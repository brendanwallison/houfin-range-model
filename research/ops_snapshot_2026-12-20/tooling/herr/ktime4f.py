import numpy as np
F='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
g=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/ro/dump_rfship.npz'); rows,cols=g['rows'],g['cols']; gp=g['l1']==9
A=[('leader','FINDWNS05_F_seg1'),('split_on_.5','HERRC270K02_F_seg2'),('split_on_.1','HERRC270S10_F_seg5'),('4f_rough','HERRC270SPL0K02_F_seg2'),('4f_final','HERRC270SPL0K02_F_seg4'),('4f_k1','HERRC270K02VS0K1_F_seg1'),('4f_.1_mid','HERRC270K02VS0H10_F_seg2')]
D={}
for nm,f in A:
    d=np.load(F+'ro_roll_'+f+'.npz'); T=d['K_flat'].shape[0]; sc=float(d['s__k_level_route_counts'])/float(d['s__k_level'])
    if not D: print([k for k in d.files if 'leav' in k.lower() or k.startswith('s__n')])
    D[nm]=dict(K=d['K_flat'].reshape(T,-1)*sc,M=d['mated'][:,rows,cols]>=.5,N=d['Na_grid'][:,rows,cols]*sc,s={k:float(d[k]) for k in d.files if 'leav' in k.lower() and d[k].size==1},sc=sc)
yrs=[1910,1940,1955,1966,1975,1985,1993,2000,2010,2020,2025]
for lab,c in [('ALL PLAINS LAND',gp),('Plains cells occupied 1966-93 in all',np.logical_and.reduce([gp&(v['M'][64:92].mean(0)>=.5) for v in D.values()])),('NON-Plains land',~gp)]:
    print(f'\n{lab} ({int(c.sum())} cells): capacity in route-count units, median [90th pct]')
    print(' '*12+''.join(f'{y:>12d}' for y in yrs))
    for nm,v in D.items(): print(f'{nm:12s}'+''.join(f'{np.median(v["K"][y-1902][c]):7.1f}[{np.percentile(v["K"][y-1902][c],90):4.0f}]'[:12].rjust(12) for y in yrs))
    print('  abundance N median')
    for nm,v in D.items(): print(f'{nm:12s}'+''.join(f'{np.median(v["N"][y-1902][c]):12.2f}' for y in yrs))
print(); 
for nm,v in D.items(): print(nm,'scale',round(v['sc'],3),{k:round(x,3) for k,x in v['s'].items()})
