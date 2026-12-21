#!/bin/bash
# start check: split readout ON, error scale .1, all four private sds .2 (fink02 overlay); start = split-on scale-.1 final; control = its own overlay
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; P=/home/breallis/houfin/venv/bin/python
I=$(ls -v /mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_HERRC270S10_F_gpu/seg*.npz | tail -1); echo "init $I"; md5sum $I
$P - <<PY
import json,re
def flat(d,p=''):
    r={}
    for k,v in (d.items() if isinstance(d,dict) else []): r.update(flat(v,p+k+'.') if isinstance(v,dict) else {p+k:v})
    return r
a=flat(json.load(open('$D/OV_KA_mv_FP_newprior_fin_local.json'))); b=flat(json.load(open('$D/OV_KA_mv_FP_newprior_fink02_local.json')))
print({k:(a.get(k),b.get(k)) for k in set(a)|set(b) if a.get(k)!=b.get(k)})
PY
grep -E "^ *HERRC270S10\)" $D/fd_one.sh | cut -c1-500
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_SCALE=0.1 HOUFIN_HERR_BASIS=$X/herr_basis_c270.npz"
export RF_SIGMA=0.5 NREP=1; rm -f $X/rf_vs_s10c.json $X/rf_vs_s10k02.json
run(){ t=$1; co=$2; th=$3; ov=$4
 bash $D/intromix_run2.sh $t $co $th IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms $FINE IMX_CODE=code_cand7jr5_finherr IMX_INIT=$I IMX_OV=$ov > /dev/null 2>&1 &
 ( for n in $(seq 100); do [ -s $X/rf_$t.json ] && break; sleep 4; done; sleep 2; pkill -f -- "run_$t( |$)" ) & }
run vs_s10c 8-11,13-18 10 OV_KA_mv_FP_newprior_fin_local.json
run vs_s10k02 19-31 13 OV_KA_mv_FP_newprior_fink02_local.json
wait
$P -c "
import json
for t in ('vs_s10c','vs_s10k02'):
  try: T=json.load(open('$X/rf_%s.json'%t))['T']; print(t,'total',round(T['total'],1),'prior',round(T['prior'],1),'data',round(T['total']-T['prior'],1))
  except Exception as e: print(t,'MISSING',e)"
