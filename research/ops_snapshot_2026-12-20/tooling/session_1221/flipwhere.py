import numpy as np
X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'; g=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/ro/dump_rfship.npz'); print([k for k in g.files]); r,c=g['rows'],g['cols']; gp=g['l1']==9
A=np.load(X+'ro_roll_4FNA_F_seg1.npz'); B=np.load(X+'ro_pt_4fnb2550.npz'); L=np.load(X+'ro_roll_FINDWNS05_F_seg1.npz')
lat=next((g[k] for k in g.files if k.lower() in('lat','lats','latitude')),None); lon=next((g[k] for k in g.files if k.lower() in('lon','lons','longitude')),None)
for e,sl in {'94-09':slice(92,108),'10-25':slice(108,124)}.items():
  f=lambda d,k:d[k].reshape(124,-1)[sl].mean(0); lam=lambda d:f(d,'Sa_flat')+f(d,'Sj_flat')*f(d,'Fmax_flat'); o=lambda d:(d['mated'][:,r,c][sl]>=.5).mean(0)>=.5; m=gp&o(A)&o(B)
  a,b,l=lam(A),lam(B),lam(L); q=m&(a<1)&(b>=1); s=m&(a<1)&(b<1); u=m&(a>=1)&(b>=1)
  N=lambda d:d['Na_grid'][:,r,c][sl].mean(0)
  for n,w in(('first only',q),('sink in both',s),('source in both',u)):
    y=lat[w] if lat is not None else -r[w]; x=lon[w] if lon is not None else c[w]
    print(e,n,w.sum(),'lat/row q10,50,90',np.round(np.quantile(y,[.1,.5,.9]),1),'lon/col',np.round(np.quantile(x,[.1,.5,.9]),1),'density A %.3f B %.3f; N/K A %.2f B %.2f; Sj A %.2f B %.2f; leader calls sink %.0f%%'%(np.median(N(A)[w]),np.median(N(B)[w]),np.median((N(A)/f(A,'K_flat'))[w]),np.median((N(B)/f(B,'K_flat'))[w]),np.median(f(A,'Sj_flat')[w]),np.median(f(B,'Sj_flat')[w]),100*np.mean(l[w]<1)))
