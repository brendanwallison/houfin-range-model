import json,re,sys
t=open('res3.txt').read(); c=open('resc.txt').read()
def J(s): return json.loads(s[s.index('{'):s.index('"code_md5"')].rstrip().rstrip(',')+'}') if '"code_md5"' in s else json.loads(s[s.index('{'):s.rindex('}')+1])
B=json.loads(c[c.index('{'):c.index('"fixed_sites"')].rstrip().rstrip(',')+'}')
parts=re.split(r'== (\w+)\n',t)
K=['objective','marginal_obs','cbc_count_nll','specimen_nll','bbl_nll','nest','natal_cost','natal_adult_ll','natal_juv_ll','oor_cost','absence_cost','native_viable_cost','gradient_max']
for i in range(1,len(parts)-1,2):
  a=parts[i]; s=parts[i+1]
  if a=='CORR': continue
  R=json.loads(s[s.index('{'):s.index('"init"')].rstrip().rstrip(',')+'}')
  dat=sum(R[k]-B[k] for k in ['marginal_obs','cbc_count_nll','specimen_nll','bbl_nll','nest','natal_cost','oor_cost','absence_cost','native_viable_cost'])
  print(a,' '.join('%s %+.2f'%(k,R[k]-B[k]) for k in K[:-1]),'gmax %.1f'%R['gradient_max'],'| listed-data %+.2f rest(prior+other) %+.2f'%(dat,R['objective']-B['objective']-dat))
