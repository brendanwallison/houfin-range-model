SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; D=$SCR/04_SCR_KAJR_HERRC270_F_gpu
ls $D $D/seg2
python3 - $D/seg2/result.json <<'P'
import json,sys
d=json.load(open(sys.argv[1])); t=d.get('terms',d)
print({k:round(t[k],1) if isinstance(t.get(k),float) else t.get(k) for k in ['objective','conditional_obs','marginal_obs','bbl_nll','cbc_count_nll','nest','natal_cost','specimen_nll','oor_cost','route_sd'] if k in t})
print([k for k in d.keys()][:20])
P
grep '^{"iteration"' $D/seg2.log | tail -2 | cut -c1-120
