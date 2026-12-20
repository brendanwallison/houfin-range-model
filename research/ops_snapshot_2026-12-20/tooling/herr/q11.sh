python3 - <<'PY'
import json
d=json.load(open('/scratch/07980/bwa386/houfin_vi/runs/dwns_mf_s1/result.json'))
def show(d,p=''):
    for k,v in d.items():
        if isinstance(v,dict) and len(str(v))>300: show(v,p+k+'.')
        elif isinstance(v,list) and len(v)>8: print(p+k,'[list',len(v),']')
        else: print(p+k,v)
show(d)
PY
