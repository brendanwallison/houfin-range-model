import json,sys
src,dst=sys.argv[1],sys.argv[2]
d=json.load(open(src))
def walk(o):
    n=0
    if isinstance(o,dict):
        for k,v in list(o.items()):
            if k=='aggregation_k':
                assert v==3.0,v; o[k]=1.0; o['_aggregation_k_kf1_comment']='12-20 KF1: Allee aggregation k fixed 3 -> 1 (hyperbolic per-capita mating; user 12-20 asked to try k = 1)'; n+=1
            else: n+=walk(v)
    elif isinstance(o,list):
        for v in o: n+=walk(v)
    return n
assert walk(d)==1
json.dump(d,open(dst,'w'),indent=1)
print('ok',dst)
