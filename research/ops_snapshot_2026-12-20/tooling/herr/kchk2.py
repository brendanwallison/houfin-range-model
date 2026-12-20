import numpy as np
F='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
g=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/ro/dump_rfship.npz'); l1,rows,cols=g['l1'],g['rows'],g['cols']; gp=l1==9
A=[('FINDW05','ro_roll_FINDW05_F_seg1.npz'),('leader','ro_roll_FINDWNS05_F_seg1.npz'),('coarse','ro_roll_HERRC270_F_seg2.npz'),('K02','ro_roll_HERRC270K02_F_seg2.npz'),('S25','ro_roll_HERRC270S25_F_seg2.npz'),('SPL0s1','ro_roll_HERRC270SPL0_F_seg1.npz')]
sl=slice(1966-1902,1993-1902+1); D={}
for nm,f in A:
    try: d=np.load(F+f)
    except Exception as e: print(nm,'missing',f); continue
    T=d['K_flat'].shape[0]; sc=float(d['s__k_level_route_counts'])/float(d['s__k_level'])
    K=d['K_flat'].reshape(T,-1)[sl].mean(0); N=d['Na_grid'][:,rows,cols][sl].mean(0); M=d['mated'][:,rows,cols]
    occ=gp&((M[sl]>=.5).mean(0)>=.5); D[nm]=(K,N,sc,occ)
common=np.logical_and.reduce([v[3] for v in D.values()]); print('common occupied GP cells 1966-93 (all arms):',int(common.sum()))
c2=D['FINDW05'][3]&D['coarse'][3]; print('FINDW05&coarse common (row 1149 set):',int(c2.sum()))
for nm,(K,N,sc,occ) in D.items():
    for lab,c in [('all-arm common',common),('row1149 set',c2)]:
        q=N[c]/K[c]; print(f"{nm:8s} {lab:15s} N/K median {np.median(q):.3f} | median K route counts {np.median(K[c]*sc):.2f}")
