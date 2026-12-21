# split readout (private terms set the level only) -> plain readout (private terms act every year), least squares on yearly fields
import numpy as np,glob,json
I='/mnt/e/Datasets/houfin/grid54/inputs_shape/J200_established1951_vlFA_nativeMX_v2_nib_nicomjfa_ens2fp/'
R='/mnt/e/Datasets/houfin/grid54/sandbox/'
B=dict(np.load(R+'ROLL/04_SCR_KAJR_FINDWNS05SW_F_gpu/seg1.npz')); s=B['manifold_factor'].ravel(); d=B['field_corr_deviation']; M=s.size
ro=np.load(R+'FIXATTR/ro_pt_ldrsw.npz'); T=ro['Sa_flat'].reshape(124,-1).shape; g=np.load(R+'SCREEN/ro/dump_rfship.npz')
f=glob.glob(I+'Z_gathered*.dat')[0]; N=T[1]; m=np.memmap(f,dtype='float32',mode='r'); m=m.reshape(124,N,-1); print(f[-60:],m.shape,'M',M,'deviation sd by field',d.std(0).round(2))
Z=np.asarray(m[:,:,:M],dtype='f8'); ov=json.load(open('/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr/OV_KA_mv_FP_newprior_fin_local.json'))
def find(o,k):
  if isinstance(o,dict):
    for a,b in o.items():
      if a==k: return b
      r=find(b,k)
      if r is not None: return r
w=find(ov,'ref_window'); print('ref window',w); yr=np.arange(124)+1902
Zr=Z[(yr>=w[0])&(yr<=w[1])].mean(0)
link=lambda x:np.log(x/(1-x)) if x.max()<1 else np.log(x)
r,c=g['rows'],g['cols']; occ=ro['mated'][:,r,c]>=.5
Y={k:ro[k].reshape(124,-1) for k in('Sa_flat','Fmax_flat','K_flat','Sj_flat')}
ts=np.arange(48,124,4); sd=[.2,.2,.2,.2]; out=np.zeros_like(d)
A=np.ones(N,bool); O=np.concatenate([occ[t] for t in ts]); X=np.concatenate([Z[t] for t in ts]); Xr=np.concatenate([Zr for t in ts]); zc=X[O].mean(0); print('rows',X.shape)
G=(X-zc).T@(X-zc)
for j,k in enumerate(Y):
  tgt=(Xr-zc)@d[:,j]; y=0
  old=Xr@(s+d[:,j])+(X-Xr)@s; new0=X@(s+d[:,j])
  nz=lambda v:v-v[O].mean()
  dn=np.linalg.solve(G/1.6+np.eye(M)/.04,(X-zc).T@tgt/1.6); out[:,j]=dn; new=X@(s+dn); e=nz(new)-nz(old); e0=nz(new0)-nz(old); w_=float(np.ravel(ro['s__w_scale'])[j])
  gam=1.0; print(f'{k:10s} amp {w_:.2f} link misfit (rms, 1%, 99%): occupied {w_*e[O].std():.2f} {w_*np.quantile(e[O],.01):+.2f} {w_*np.quantile(e[O],.99):+.2f}; empty {w_*e[~O].std():.2f} {w_*np.quantile(e[~O],.01):+.2f} {w_*np.quantile(e[~O],.99):+.2f} | unconverted empty 99% {w_*np.quantile(e0[~O],.99):+.2f}, occupied {w_*e0[O].std():.2f}; private sd {dn.std():.3f}')
v={kk:vv.copy() for kk,vv in B.items()}; v['field_corr_deviation']=out
np.savez(R+'ROLL/fdpts/4FNC_ls.npz',**v)
