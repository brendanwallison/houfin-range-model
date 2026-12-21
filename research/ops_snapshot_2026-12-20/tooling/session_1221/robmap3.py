import numpy as np,json,sys
X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
g=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/ro/dump_rfship.npz'); r,c=g['rows'],g['cols']; gp=g['l1']==9
P={'leader':'ro_roll_FINDWNS05_F_seg1','leader alt':'ro_pt_ldrsw','simpA':'ro_roll_4FNA_F_seg1','simpB now':'ro_pt_4fnb2550','simpC now':'ro_pt_'+sys.argv[1],'simp+sev':'ro_roll_HERRC270K02VS0H0_F_seg2'}
D={n:np.load(X+p+'.npz') for n,p in P.items()}; print(list(D['simpA'].keys()))
E={'51-65':slice(49,64),'66-93':slice(64,92),'94-09':slice(92,108),'10-25':slice(108,124)}
for dom,dm in (('Plains',gp),('All land',np.ones(gp.size,bool))):
  for e,sl in E.items():
    Q={}
    for n,d in D.items():
      f=lambda k:d[k].reshape(124,-1)[sl].mean(0)
      lam=f('Sa_flat')+f('Sj_flat')*f('Fmax_flat'); occ=dm&((d['mated'][:,r,c][sl]>=.5).mean(0)>=.5); N=d['Na_grid'][:,r,c][sl].mean(0); Q[n]=(lam,occ,N)
    print('\n',dom,e)
    for n,(l,o,N) in Q.items():
      s=o&(l<1); print('  %-10s occ %4d | sinks land %.1f occ %.1f breeders %.1f | median lam occ %.3f, within .05 of 1: %.0f%%'%(n,o.sum(),100*s.sum()/dm.sum(),100*s.sum()/o.sum(),100*N[s].sum()/N[o].sum(),np.median(l[o]),100*np.mean(abs(l[o]-1)<.05)))
    for a,b in (('simpA','simpC now'),('simpB now','simpC now'),('simpA','simpB now'),('simpA','leader'),('simpB now','leader'),('simpA','leader alt'),('leader','leader alt'),('simpA','simp+sev')):
      la,oa,Na=Q[a]; lb,ob,Nb=Q[b]; m=oa&ob; sa,sb=la[m]<1,lb[m]<1
      print('  %-10s vs %-10s same source/sink label %.0f%% ; sinks shared %.0f%% (only first %d, only second %d) ; lam corr %.2f'%(a,b,100*np.mean(sa==sb),100*(sa&sb).sum()/max((sa|sb).sum(),1),(sa&~sb).sum(),(sb&~sa).sum(),np.corrcoef(la[m],lb[m])[0,1]))
sl=E['66-93']; m=gp.copy()
for d in D.values(): m&=(d['mated'][:,r,c][sl]>=.5).mean(0)>=.5
for n,d in D.items():
  f=lambda k:d[k].reshape(124,-1)[sl].mean(0)[m]; a,j,F,K=(f(k) for k in('Sa_flat','Sj_flat','Fmax_flat','K_flat')); sc=float(d['s__k_level_route_counts'])/float(d['s__k_level'])
  print(n,int(m.sum()),'Sj %.3f Sa %.3f F %.2f K %.2f N/K %.3f'%(np.median(j),np.median(a),np.median(F),sc*np.median(K),np.median(d['Na_grid'][:,r,c][sl].mean(0)[m]/f('K_flat'))))
for n,d in D.items(): print(n,{k[3:]:np.round(np.ravel(d[k]),3).tolist() for k in d.keys() if 'leave_real' in k or 'disp_real_km' in k})
L=json.load(open(X+'rf_t_FINDWNS05_final.json'))['T']
for n,t in (('simpA','4FNA_seg1'),('simpB now','4fnb2550'),('simpC now',sys.argv[1])):
  try: T=json.load(open(X+f'rf_t_{t}.json'))['T']; print(n,'vs leader',{k:round(T[k]-L[k],1) for k in T if k in L and abs(T[k]-L[k])>.05},'data',round(T['total']-T['prior']-L['total']+L['prior'],1))
  except Exception as e: print(n,'terms',e)
