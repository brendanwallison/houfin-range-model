#!/bin/bash
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$S/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL; P=/home/breallis/houfin/venv/bin/python; cd $D
$P - <<'PY'
s=open('rf_jvp.py').read()
a="            else: pri = pri - v\n"; b="        T['residual'] = obj - sum(v for k, v in T.items() if k != 'total')\n"
assert s.count(a)==1 and s.count(b)==1
s=s.replace(a,"            else: pri = pri - v; PS['ps:' + nm] = -v\n").replace("        pri, nest, oth = 0., 0., 0.\n","        pri, nest, oth = 0., 0., 0.; PS = {}\n").replace(b,b+"        T.update(PS)\n")
open('rf_jvp_ps.py','w').write(s); assert 'PS = {}' in s
PY
sed 's/rf_jvp\.py/rf_jvp_ps.py/' runrf_jvp_mts.sh > runrf_jvp_ps.sh; sed 's/runrf_jvp_mts\.sh/runrf_jvp_ps.sh/g' terms_one.sh > terms_ps.sh; bash -n terms_ps.sh || exit 1
export NREP=1
for pr in "FINDWNS05:$R/04_SCR_KAJR_FINDWNS05_F_gpu/seg1.npz:ps_ldr:8-11,13-15" "FINDWNS05SW:$R/fdpts/LDRSW_i1780.npz:ps_sw:16-23" "4FNA:$R/fdpts/4FNA_final.npz:ps_4fna:24-31"; do IFS=: read a f t c <<< "$pr"; rm -f $X/rf_$t.json
 bash $D/terms_ps.sh $a $f $t $c 7 > $X/log_wrap_$t.txt 2>&1 &
 ( for n in $(seq 180); do [ -s $X/rf_$t.json ] && grep -q '"T"' $X/rf_$t.json && break; sleep 3; done; sleep 2; pkill -f -- "run_$t( |$)" ) & done; wait
$P -I - <<PY
import json
T={t:json.load(open('$X/rf_ps_%s.json'%t))['T'] for t in ('ldr','sw','4fna')}
print('total prior',{t:round(v['prior'],1) for t,v in T.items()})
ks={k for v in T.values() for k in v if k.startswith('ps:')}; r=[(k[3:],*(T[t].get(k,0.) for t in ('ldr','sw','4fna'))) for k in ks]
print('%-34s %9s %9s %9s | sw-ldr 4fna-ldr'%('prior','leader','alt','simpl'))
for k,l,s,f in sorted(r,key=lambda x:-max(abs(x[2]-x[1]),abs(x[3]-x[1])))[:24]: print('%-34s %9.1f %9.1f %9.1f | %+7.1f %+7.1f'%(k,l,s,f,s-l,f-l))
PY
