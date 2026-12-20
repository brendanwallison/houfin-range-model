import json,sys
src,dst=sys.argv[1],sys.argv[2]
d=json.load(open(src))
pm=d['population_model']
def find(o,path=''):
    if isinstance(o,dict):
        for k,v in o.items():
            if k=='pinned_sites': yield o,path
            yield from find(v,path+'/'+k)
hits=list(find(d)); assert len(hits)==1,hits
ps=hits[0][0]['pinned_sites']; print('pinned at',hits[0][1],ps)
assert abs(ps['n50_raw']+3.756179450393213)<1e-12 and abs(pm['capacity_floor_internal']-0.011551952317975496)<1e-15
ps['n50_raw']=-3.0514135951980825; pm['capacity_floor_internal']=0.023103904635950998
pm['_al2_comment']='12-14 doubled-Allee arm (user approved): n50 = 2x the pinned value (softplus .0231 -> .0462 route counts, ~.074 birds/km2 at PIF 40 M, inside Veit & Lewis .025-.125); capacity_floor_internal doubled to keep 10 x n50 (internal = route counts / gauge 20).'
json.dump(d,open(dst,'w'),indent=2); print('wrote',dst)
