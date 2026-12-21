import numpy as np
R='/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts/'; A,B,C=(np.load(R+f) for f in('4FNA_final.npz','4FNB_i2550.npz','4FNC_i790.npz'))
rows=[]
for k in A.files:
  a,b,c=(np.ravel(d[k]).astype(float) for d in(A,B,C)); rows.append((np.sqrt(((a-c)**2).sum()),k,a,b,c))
for d,k,a,b,c in sorted(rows,reverse=True,key=lambda t:t[0]/np.sqrt(t[2].size))[:26]:
  if a.size<=6: print(k,a.size,'A',a.round(2),'B',b.round(2),'C',c.round(2))
  else: print(k,a.size,'rms A-C %.2f B-C %.2f A-B %.2f'%(np.sqrt(((a-c)**2).mean()),np.sqrt(((b-c)**2).mean()),np.sqrt(((a-b)**2).mean())))
