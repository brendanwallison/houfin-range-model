# growth at low density lam = Sa + Sj*F, solution 1 vs 2 on shared occupied Plains cells: which rate changes cancel, which flip labels (Shapley split)
import numpy as np,sys
X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'; g=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/ro/dump_rfship.npz'); r,c=g['rows'],g['cols']; gp=g['l1']==9
A=np.load(X+'ro_roll_4FNA_F_seg1.npz'); B=np.load(X+f'ro_pt_{sys.argv[1]}.npz')
for e,sl in {'66-93':slice(64,92),'94-09':slice(92,108),'10-25':slice(108,124)}.items():
  f=lambda d,k:d[k].reshape(124,-1)[sl].mean(0); o=lambda d:(d['mated'][:,r,c][sl]>=.5).mean(0)>=.5; m=gp&o(A)&o(B)
  a,j,F=[(f(A,k)[m],f(B,k)[m]) for k in('Sa_flat','Sj_flat','Fmax_flat')]
  la,lb=a[0]+j[0]*F[0],a[1]+j[1]*F[1]; dS=a[1]-a[0]; dJ=(j[1]-j[0])*(F[0]+F[1])/2; dF=(F[1]-F[0])*(j[0]+j[1])/2
  p=lambda x:'%+.3f (sd %.3f)'%(np.median(x),x.std())
  print(e,'cells',m.sum(),'| change in growth',p(lb-la),'= adult',p(dS),'+ juvenile',p(dJ),'+ fecundity',p(dF),'; recruitment net',p(dJ+dF),'; corr(adult, recruitment) %.2f corr(juv,fec) %.2f'%(np.corrcoef(dS,dJ+dF)[0,1],np.corrcoef(dJ,dF)[0,1]))
  for n,q in (('sink only in first',(la<1)&(lb>=1)),('sink only in second',(la>=1)&(lb<1))):
    if q.sum(): print('   ',n,q.sum(),'growth %.2f -> %.2f; adult %+.3f juvenile %+.3f fecundity %+.3f'%(np.median(la[q]),np.median(lb[q]),np.median(dS[q]),np.median(dJ[q]),np.median(dF[q])))
  KA,KB=f(A,'K_flat')[m],f(B,'K_flat')[m]; NA,NB=[d['Na_grid'][:,r,c][sl].mean(0)[m] for d in(A,B)]
  print('    density ratio second/first %.2f, capacity ratio %.2f, corr log density %.3f, corr adult surv %.2f juv %.2f fec %.2f cap %.2f'%(np.median(NB/NA),np.median(KB/KA),np.corrcoef(np.log(NA+1e-9),np.log(NB+1e-9))[0,1],*[np.corrcoef(u,v)[0,1] for u,v in(a,j,F,(KA,KB))]))
