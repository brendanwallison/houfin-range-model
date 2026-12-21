import numpy as np
X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'; g=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/ro/dump_rfship.npz'); gp=g['l1']==9; r,c=g['rows'],g['cols']; sl=slice(64,92)
A=[('leader','FINDWNS05_F_seg1'),('.1 original','HERRC270K02VS0H10_F_seg3'),('.1 nudge 1','HERRC270K02VS0H10R_F_seg2'),('.1 nudge 2','HERRC270K02VS0H10R_F_seg3'),('.25','HERRC270K02VS0H25_F_seg1')]
D={n:np.load(X+'ro_roll_'+f+'.npz') for n,f in A}
occ=np.logical_and.reduce([gp&((d['mated'][:,r,c][sl]>=.5).mean(0)>=.5) for d in D.values()])
f=lambda d,k:d[k].reshape(124,-1)[sl].mean(0)[occ]
print('occupied Plains 1966-93,',int(occ.sum()),'cells, medians')
for n,d in D.items():
    sa,sj,F,K=(f(d,k) for k in ('Sa_flat','Sj_flat','Fmax_flat','K_flat')); lam=sa+sj*F; N=d['Na_grid'][:,r,c][sl].mean(0)[occ]
    print(f"{n:12s} ad surv {np.median(sa):.3f} juv surv {np.median(sj):.3f} fec {np.median(F):.2f} recruits {np.median(sj*F):.3f} growth {np.median(lam):.3f} (sd {lam.std():.3f}) sinks {np.mean(lam<1):.2f} K {20*np.median(K):.1f} N/K {np.median(N/K):.3f}")
