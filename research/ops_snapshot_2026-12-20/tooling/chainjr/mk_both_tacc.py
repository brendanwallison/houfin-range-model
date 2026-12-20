import json,sys,numpy as np
src,dst=sys.argv[1:3]; ip=sys.argv[3] if len(sys.argv)>3 else None; op=sys.argv[4] if len(sys.argv)>4 else None
d=json.load(open(src)); pm=d['population_model']; ps=pm['pinned_sites']
assert abs(ps.pop('n50_raw')+3.756179450393213)<1e-12
assert abs(ps.pop('log_inv_total')+1.9988)<1e-12
assert ps=={}, ps
ap=pm['allee_prior']; ap['n50_raw_loc']=-3.756179450393213; ap['n50_raw_scale']=0.10
ip_=pm['invasion_pulse_prior']; assert ip_['form']=='single'
ip_['total_median']=float(np.exp(-1.9988)); ip_['total_log_sd']=0.10
pm['_both_free_comment']=('12-15 (user): Allee n50 and 1951 founder total float slightly free. n50_raw ~ N(-3.756 pinned, 0.10); '
  'capacity floor 10 x n50 via HOUFIN_FLOOR_N50=10 (code_cand7jr5fl); log founders ~ N(log 280 = -1.9988, 0.10). Built from the _f280 overlay.')
json.dump(d,open(dst,'w'),indent=2); print('overlay',dst)
if ip:
    p=dict(np.load(ip)); assert 'n50_raw' not in p and 'log_inv_total' not in p
    p['n50_raw']=np.asarray(-3.756179450393213); p['log_inv_total']=np.asarray(-1.9988); np.savez(op,**p); print('init',op,len(p))
