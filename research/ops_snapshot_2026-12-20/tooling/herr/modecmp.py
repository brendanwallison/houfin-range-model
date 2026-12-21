import numpy as np
R='/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/'
A=dict(np.load(R+'K02S0/seg3.npz')); B=dict(np.load(R+'K02VZS5/seg2.npz')); C=dict(np.load(R+'K02_hops/r3_seg2_215733.npz'))
def f(z,k): return np.asarray(z[k],float).ravel()
rows=[]
for k in A:
    if k not in B or k not in C or A[k].dtype.kind not in 'fi' or A[k].shape!=B[k].shape: continue
    a,b,c=f(A,k),f(B,k),f(C,k); rows.append((np.linalg.norm(a-b),k,a.size,np.linalg.norm(a-c),np.linalg.norm(b-c),np.linalg.norm(a)))
rows.sort(reverse=True)
print('param size |uns-5yr| |uns-rough| |5yr-rough| |uns|')
for d,k,n,e,g,m in rows[:22]: print(f'{k:32s}{n:6d}{d:9.3f}{e:9.3f}{g:9.3f}{m:9.2f}')
s=lambda i:np.sqrt(sum(r[i]**2 for r in rows)); print('TOTAL',*(round(s(i),2) for i in (0,3,4,5)))
