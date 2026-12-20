import json,sys,numpy as np
src,dst,ip,op=sys.argv[1:5]
d=json.load(open(src,encoding='utf-8')); pm=d['population_model']; ps=pm['pinned_sites']
assert abs(ps.pop('n50_raw')+3.756179450393213)<1e-12
assert abs(ps.pop('log_inv_total')+1.9988)<1e-12
assert ps=={} , ps
ap=pm['allee_prior']; ap['n50_raw_loc']=-3.756179450393213; ap['n50_raw_scale']=0.10
ip_=pm['invasion_pulse_prior']; assert ip_['form']=='single'
ip_['total_median']=float(np.exp(-1.9988)); ip_['total_log_sd']=0.10
pm['_both_free_comment']=('12-15 (user): Allee n50 and 1951 founder total float slightly free. n50_raw ~ N(-3.756 pinned value, 0.10) '
  '(user 11-18 limit); capacity floor tied to 10 x n50 via HOUFIN_FLOOR_N50=10; log founder total ~ N(log 280 birds = -1.9988, 0.10) '
  '(90% ~240-330 birds). Start = 280-founder corrected refit (KAJR5_F280).')
json.dump(d,open(dst,'w',encoding='utf-8'),indent=2)
p=dict(np.load(ip)); assert 'n50_raw' not in p and 'log_inv_total' not in p, [k for k in p if 'n50' in k or 'inv' in k]
p['n50_raw']=np.asarray(-3.756179450393213); p['log_inv_total']=np.asarray(-1.9988); np.savez(op,**p); print('wrote',dst,op,len(p))
