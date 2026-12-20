import numpy as np
D=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_JR/cache/FINDW.npz',allow_pickle=True)
print([k for k in D.keys() if k.startswith('audit') or 'km' in k or 'dist' in k or 'arr' in k.lower()])
