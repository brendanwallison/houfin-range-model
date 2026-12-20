import json,sys,numpy as np
src,dst,ip,op=sys.argv[1:5]
d=json.load(open(src)); pm=d['population_model']
v=pm['pinned_sites'].pop('n50_raw'); assert abs(v+3.756179450393213)<1e-12
ap=pm['allee_prior']; print('old prior',ap['n50_raw_loc'],ap['n50_raw_scale'])
ap['n50_raw_loc']=-3.756179450393213; ap['n50_raw_scale']=0.2
pm['_alfree_comment']='12-14 free-Allee arm (user): n50_raw free, prior N(pinned -3.756, 0.2) (~+-20% on n50); capacity floor tied to 10 x n50 via HOUFIN_FLOOR_N50=10 (patch_floor1214).'
json.dump(d,open(dst,'w'),indent=2)
p=dict(np.load(ip)); assert 'n50_raw' not in p; p['n50_raw']=np.asarray(-3.756179450393213); np.savez(op,**p); print('wrote',dst,op)
from scipy.stats import norm
print('prior logpdf old pinned',norm.logpdf(-3.756179450393213,-3.4915,.25),'new',norm.logpdf(-3.756179450393213,-3.756179450393213,.2))
