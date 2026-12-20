import numpy as np, pickle, sys
X='E:/Datasets/houfin/grid54/sandbox/FIXATTR/'
A=np.load(X+'ro_rel_mf1p.npz',allow_pickle=True); B=np.load(X+'ro_rel_mf1m.npz',allow_pickle=True)
try:
    yr=np.asarray(pickle.load(open('E:/Datasets/houfin/grid54/inputs_shape/J200_established1951_vlFA_nativeMX_v2_nib_nicomjfa_ens2fp/metadata.pkl','rb'))['years'])
except Exception as e: yr=np.arange(124); print(e)
Na=A['Na_grid']; Nb=B['Na_grid']; Ma=A['mated']; Mb=B['mated']
T=Na.shape[0]; print('T',T,'years',yr[0],yr[-1], len(yr))
off=T-len(yr)
d=np.abs(Na-Nb); dm=np.abs(Ma-Mb)
for t in range(T):
    if d[t].max()>1e-3 or dm[t].max()>1e-2:
        i=np.unravel_index(np.argmax(d[t]),d[t].shape); j=np.unravel_index(np.argmax(dm[t]),dm[t].shape)
        y=yr[t-off] if t>=off else 'spin%d'%t
        print(t,y,'maxdN %.3g at %s (N %.3g/%.3g)'%(d[t].max(),i,Na[t][i],Nb[t][i]),'| cells dN>1e-2: %d'%(d[t]>1e-2).sum(),'| maxdMated %.3g at %s (%.3g/%.3g) n>0.1: %d'%(dm[t].max(),j,Ma[t][j],Mb[t][j],(dm[t]>.1).sum()))
        if t>T-3 or (d[t]>1e-2).sum()>300: break
