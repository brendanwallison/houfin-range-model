import numpy as np,json,glob
R='/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts/'
A=np.load(R+'4FNA_final.npz');B=np.load(R+'4FNB_i2550.npz');C=np.load(R+'4FNC_s2i1040.npz')
print('%-28s %10s %10s %10s'%('param','first','second','third'))
for k in sorted(C.files):
  c=np.ravel(C[k]).astype(float)
  if c.size<=8:
    for i in range(c.size): print('%-28s %10.3f %10.3f %10.3f'%(k+('[%d]'%i if c.size>1 else ''),np.ravel(A[k])[i],np.ravel(B[k])[i],c[i]))
  else: print('%-28s size %d rms %.3f %.3f %.3f maxabs third %.2f'%(k,c.size,np.sqrt(np.mean(np.ravel(A[k])**2.)),np.sqrt(np.mean(np.ravel(B[k])**2.)),np.sqrt(np.mean(c**2)),np.abs(c).max()))
d=C['field_corr_deviation'].reshape(-1,4); print('private-term sd by column Sa,Fmax,K,Sj / .2:',(d.std(0)/.2).round(2),'max|z|',(np.abs(d).max(0)/.2).round(1))
