import numpy as np
F='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
g=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/ro/dump_rfship.npz'); rows,cols=g['rows'],g['cols']; gp=g['l1']==9
A=[('FINDW05','ro_roll_FINDW05_F_seg1.npz'),('leader','ro_roll_FINDWNS05_F_seg1.npz'),('coarse','ro_roll_HERRC270_F_seg2.npz'),('K02','ro_roll_HERRC270K02_F_seg2.npz'),('S25','ro_roll_HERRC270S25_F_seg2.npz'),('SPL0s1','ro_roll_HERRC270SPL0_F_seg1.npz')]
D={}
for nm,f in A:
    d=np.load(F+f); T=d['K_flat'].shape[0]; sc=float(d['s__k_level_route_counts'])/float(d['s__k_level'])
    D[nm]=(d['K_flat'].reshape(T,-1)*sc, (d['mated'][:,rows,cols]>=.5))
sl=slice(64,92)
occ66=np.logical_and.reduce([gp&((v[1][sl]).mean(0)>=.5) for v in D.values()])
occ10=np.logical_and.reduce([gp&((v[1][108:124]).mean(0)>=.5) for v in D.values()])
print('cells: occupied 1966-93 in all arms',int(occ66.sum()),'| occupied 2010-25 in all arms',int(occ10.sum()),'| all GP land',int(gp.sum()))
yrs=[1940,1955,1966,1975,1985,1993,2000,2010,2020,2025]
for lab,c in [('fixed cells occupied 1966-93',occ66),('fixed cells occupied 2010-25',occ10),('all Plains land',gp)]:
    print('\n'+lab+': median capacity (route counts) by year')
    print('arm     '+' '.join(f'{y:>6d}' for y in yrs)+'   2020/1966')
    for nm,(K,M) in D.items():
        v=[np.median(K[y-1902][c]) for y in yrs]; print(f'{nm:8s}'+' '.join(f'{x:6.2f}' for x in v)+f'   {v[8]/v[2]:.2f}')
