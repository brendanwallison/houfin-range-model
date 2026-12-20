import json,sys
src,dst=sys.argv[1],sys.argv[2]
d=json.load(open(src))
def walk(o):
    n=0
    if isinstance(o,dict):
        for k,v in list(o.items()):
            if k=='deviation_sd_fields':
                assert v==[0.2,0.2,1.0,0.2],v; o[k]=[0.2,0.2,0.2,0.2]; o['_deviation_sd_fields_k02_comment']='12-19 K02: capacity private-term deviation sd 1.0->0.2, same as the other three fields (row 1151)'; n+=1
            else: n+=walk(v)
    elif isinstance(o,list):
        for v in o: n+=walk(v)
    return n
assert walk(d)==1
json.dump(d,open(dst,'w'),indent=1)
print('ok',dst)
