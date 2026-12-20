import sys,re
root=sys.argv[1]
f=root+'/src/model/age_fields.py'; s=open(f,newline='',encoding='utf-8').read()
a='    compounding_pk=None,   # patch_pcpk1125'
assert s.count(a)==1; s=s.replace(a,'    floor_k=None,          # patch_floor1214: capacity floor tied to n50 (HOUFIN_FLOOR_N50 = multiple); None = config constant\n'+a)
b='        K_val = K_val + _FLOOR\n'
assert s.count(b)==1; s=s.replace(b,'        K_val = K_val + (_FLOOR if floor_k is None else floor_k)   # patch_floor1214\n')
open(f,'w',newline='',encoding='utf-8').write(s)
g=root+'/src/model/age_priors.py'; t=open(g,newline='',encoding='utf-8').read()
c='        compounding_pk=_pcpk_in,\n      )'
assert t.count(c)==1; t=t.replace(c,"        compounding_pk=_pcpk_in,\n        floor_k=((float(os.environ['HOUFIN_FLOOR_N50']) * jnp.log(2.0) / priors['allee_gamma'])   # patch_floor1214: floor = m x n50 (internal units)\n                 if os.environ.get('HOUFIN_FLOOR_N50') else None),\n      )")
assert re.search(r'^import os|^import .*\bos\b', t, re.M), 'os not imported'
open(g,'w',newline='',encoding='utf-8').write(t); print('patched')
