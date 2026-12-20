#!/bin/bash
# 12-18 FDEP05 start scan: pure replacement (DD=0), fitness slope b = 0 / 1 / 2 (q .375/.5/.625), FINSD05 optimum otherwise
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
/home/breallis/houfin/venv/bin/python -c "
import numpy as np
d=dict(np.load('$X/init_fdep_ident.npz'))
for q in (.375,.5,.625):
  e=dict(d); e['depf_q_juv_b']=np.asarray(q,d['depf_q_juv_b'].dtype); e['depf_q_ad_b']=np.asarray(q,d['depf_q_ad_b'].dtype)
  np.savez('$X/init_fdep_q%03d.npz'%int(q*1000),**e)
print('ok')"
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1"
export RF_SIGMA=0.5
for qc in 375:8-11:4 500:25-28:4 625:29-31:3; do IFS=: read q cc n <<< "$qc"
 bash $D/intromix_run2.sh t_FDEP_s$q $cc $n IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms IMX_INIT=$X/init_fdep_q$q.npz IMX_CODE=code_cand7jr5_finfd $FINE HOUFIN_DEP_FIT=1 IMX_OV=OV_KA_mv_FP_newprior_fdep_local.json &
 done
wait
