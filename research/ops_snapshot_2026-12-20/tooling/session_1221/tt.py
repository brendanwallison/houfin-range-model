import json
X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/rf_'
T={n:json.load(open(X+f+'.json'))['T'] for n,f in dict(first='t_4FNA_seg1',third='t_4fnc2150',early='t_4fnc790').items()}
print({k:round(T['third'][k]-T['first'][k],1) for k in T['third'] if k in T['first']}); print({n:round(t['total'],1) for n,t in T.items()})
import math; print('disease share of ceiling intro',1/(1+math.exp(-2.858)),'native',1/(1+math.exp(-2.858+4.491)))
