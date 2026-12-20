import json,sys
src,dst=sys.argv[1:3]; d=json.load(open(src)); pm=d['population_model']; ps=pm['pinned_sites']
assert abs(ps['log_inv_total']+1.7227665977411035)<1e-12, ps
ps['log_inv_total']=-1.9988
pm['_f280_comment']='12-14 founders-280 arm on the corrected model (user agreed): pinned_sites.log_inv_total -1.7228 (369) -> -1.9988 (280), as the 12-10 RVFlo arm.'
json.dump(d,open(dst,'w'),indent=2); print('ok',ps)
