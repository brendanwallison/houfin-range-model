# Juvenile survival intercept (alpha_j) spread across sampler particles (row 1290 method).
import numpy as np, sys
V='/mnt/e/Datasets/houfin/grid54/sandbox/VI_4FN/'
m=np.load(V+'4FN_mass.npz',allow_pickle=True); P=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts/4FNC_final.npz')
off=0; idx={}
for n in m['names']:
    s=int(np.asarray(P[n]).size); idx[str(n)]=(off,s); off+=s
i=idx['alpha_j'][0]
X=np.concatenate([np.load(V+d+'/draws.npz')['x'] for d in ['4fnc_flow2_s1','4fnc_flow2_s2']])
cm,cs=X[:,i].mean(),X[:,i].std(); sdp=.1575/cs; mu=2.9675-sdp*cm
print('check leader %.4f prior sd %.4f'%(mu+sdp*m['x0_init'][i], sdp))
z=np.load(sys.argv[1]); print('keys',z.files)
a=mu+sdp*z['x'][:,i]
print('stage',int(z['stage']),'b %.4f'%float(z['b']),'alpha_j mean %.3f sd %.3f q05 %.3f q50 %.3f q95 %.3f min %.3f max %.3f'%(a.mean(),a.std(),*np.percentile(a,[5,50,95]),a.min(),a.max()),
      'share<2.6 %.3f share<2.5 %.3f'%((a<2.6).mean(),(a<2.5).mean()), 'unique', len(np.unique(z['x'][:,i])))
