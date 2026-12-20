import json
F='E:/Datasets/houfin/grid54/sandbox/FIXATTR/'
a=json.load(open(F+'rf_t_FIN_F.json'))['T']; b=json.load(open(F+'rf_t_FINFKX_F.json'))['T']
for k in a:
    if abs(a[k])>0 or abs(b[k])>0: print(f'{k:14s} FIN {a[k]:10.1f}  FKX{b[k]:10.1f}  diff {b[k]-a[k]:+8.1f}')
