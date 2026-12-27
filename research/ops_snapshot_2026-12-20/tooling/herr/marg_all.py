import numpy as np, sys
V='/mnt/e/Datasets/houfin/grid54/sandbox/VI_4FN/'
X=np.concatenate([np.load(V+d+'/draws.npz')['x'] for d in ['4fnc_flow2_s1','4fnc_flow2_s2']]); fs=X.std(0); fm=X.mean(0)
for f in sys.argv[1:]:
    z=np.load(f); x=z['x']; r=x.std(0)/fs; sh=(x.mean(0)-fm)/fs
    print(f.split('_')[-1],'b %.3f'%float(z['b']),'SD ratio (415 coords): median %.2f q10 %.2f q90 %.2f max %.2f (coord %d); >1.2: %d; <0.8: %d; |shift| median %.2f max %.2f'%(np.median(r),*np.percentile(r,[10,90]),r.max(),r.argmax(),(r>1.2).sum(),(r<.8).sum(),np.median(abs(sh)),abs(sh).max()))
