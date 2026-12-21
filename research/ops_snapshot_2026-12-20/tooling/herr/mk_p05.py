import json,sys
src,dst=sys.argv[1],sys.argv[2]
d=json.load(open(src))
def walk(o):
    n=0
    if isinstance(o,dict):
        for k,v in list(o.items()):
            if k=='deviation_sd_fields':
                assert v==[0.2,0.2,0.2,0.2],v; o[k]=[0.05,0.05,0.05,0.05]; o['_deviation_sd_fields_p01_comment']='12-20 P05: all four private-term deviation sds .2 -> .05 (user 12-20: weaker private terms to reduce Allee knife edges)'; n+=1
            else: n+=walk(v)
    elif isinstance(o,list):
        for v in o: n+=walk(v)
    return n
assert walk(d)==1
json.dump(d,open(dst,'w'),indent=1)
print('ok',dst)
