import numpy as np
F='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
g=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/ro/dump_rfship.npz'); l1,rows,cols=g['l1'],g['rows'],g['cols']; gp=l1==9
R={}
for nm,f in [('FINDW05','ro_roll_FINDW05_F_seg1.npz'),('coarse','ro_roll_HERRC270_F_seg2.npz'),('fine','ro_roll_HERRS50REL_F_seg2.npz')]:
    d=np.load(F+f); T=d['K_flat'].shape[0]
    sc=float(d['s__k_level_route_counts'])/float(d['s__k_level'])
    K=d['K_flat'].reshape(T,-1)*sc; M=d['mated'][:,rows,cols]
    R[nm]=(K,M); print(nm,'k_level',float(d['s__k_level']),'route',float(d['s__k_level_route_counts']),'scale',round(sc,3))
sl=slice(1966-1902,1993-1902+1)
occ={k:gp&((v[1][sl]>=.5).mean(0)>=.5) for k,v in R.items()}
common=occ['FINDW05']&occ['coarse']; print('occupied GP cells',{k:int(v.sum()) for k,v in occ.items()},'common',int(common.sum()))
for nm in R:
    Km=R[nm][0][sl].mean(0)
    print(f"{nm:8s} median K: own occupied {np.median(Km[occ[nm]]):.2f} | common occupied {np.median(Km[common]):.2f} | all GP land {np.median(Km[gp]):.2f} | mean all GP {Km[gp].mean():.2f}")
r=R['coarse'][0][sl].mean(0)[gp]/R['FINDW05'][0][sl].mean(0)[gp]
print('coarse/FINDW05 per-cell K ratio over GP land: quantiles 5/25/50/75/95', np.round(np.quantile(r,[.05,.25,.5,.75,.95]),2))
for y in [1966,1975,1985,1993,2000,2015]:
    t=y-1902; print(y, {k:round(float(np.median(v[0][t][gp])),2) for k,v in R.items()})
# where FINDW05 occupies but coarse doesn't
only=occ['FINDW05']&~occ['coarse']; print('FINDW05-only occupied',int(only.sum()),'their median K FINDW05',np.median(R['FINDW05'][0][sl].mean(0)[only]).round(2))
print('--- is K binding? 1966-93, common occupied GP cells')
for nm,f in [('FINDW05','ro_roll_FINDW05_F_seg1.npz'),('coarse','ro_roll_HERRC270_F_seg2.npz'),('fine','ro_roll_HERRS50REL_F_seg2.npz')]:
    d=np.load(F+f); T=d['K_flat'].shape[0]; K=d['K_flat'].reshape(T,-1)[sl].mean(0); N=d['Na_grid'][:,rows,cols][sl].mean(0)
    Sa,Sj,Fm=(d[k].reshape(T,-1)[sl].mean(0) for k in ('Sa_flat','Sj_flat','Fmax_flat')); lam=Sa+Sj*Fm
    c=common; q=N[c]/K[c]
    print(f"{nm:8s} N/K median {np.median(q):.3f} 90% {np.quantile(q,.9):.3f} | median N {np.median(N[c]):.4f} | lam<1 share {np.mean(lam[c]<1):.2f} | N/K in lam>=1 cells {np.median(q[lam[c]>=1]) if (lam[c]>=1).any() else np.nan:.3f}")
