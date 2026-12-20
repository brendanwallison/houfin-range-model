#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL
P=$R/04_SCR_KAJR_FINSD05_F_gpu/seg2.npz
/home/breallis/houfin/venv/bin/python -c "
import numpy as np
d=dict(np.load('$X/init_fdep_ident.npz'))
for q in (.75,.875):
  e=dict(d); e['depf_q_juv_b']=np.asarray(q,d['depf_q_juv_b'].dtype); e['depf_q_ad_b']=np.asarray(q,d['depf_q_ad_b'].dtype); np.savez('$X/init_fdep_q%03d.npz'%int(q*1000),**e)
h=dict(np.load('$P')); h['herr_a_raw']=np.zeros((791,12)); h['herr_g_raw']=np.zeros((791,12)); np.savez('$X/init_herr0.npz',**h); print('inits ok')"
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1"
export RF_SIGMA=0.5
C="IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms"
bash $D/intromix_run2.sh t_FDEP_s750 13-16 4 $C IMX_INIT=$X/init_fdep_q750.npz IMX_CODE=code_cand7jr5_finfd $FINE HOUFIN_DEP_FIT=1 IMX_OV=OV_KA_mv_FP_newprior_fdep_local.json &
bash $D/intromix_run2.sh t_FDEP_s875 17-20 4 $C IMX_INIT=$X/init_fdep_q875.npz IMX_CODE=code_cand7jr5_finfd $FINE HOUFIN_DEP_FIT=1 IMX_OV=OV_KA_mv_FP_newprior_fdep_local.json &
bash $D/intromix_run2.sh t_HERR_identA 21-24 4 $C IMX_INIT=$P IMX_CODE=code_cand7jr5_finherr $FINE IMX_OV=OV_KA_mv_FP_newprior_fin_local.json &
bash $D/intromix_run2.sh t_HERR_identB 8-11 4 $C IMX_INIT=$X/init_herr0.npz IMX_CODE=code_cand7jr5_finherr $FINE HOUFIN_HERR=1 HOUFIN_HERR_BASIS=$X/herr_basis_k12.npz IMX_OV=OV_KA_mv_FP_newprior_fin_local.json &
# stop each run once its terms are written (gradient pass not needed)
for t in t_FDEP_s750 t_FDEP_s875 t_HERR_identA t_HERR_identB; do
 ( while [ ! -s $X/rf_$t.json ]; do sleep 30; done; sleep 5; pkill -f -- "run_$t( |$)" ; echo "$t terms written, stopped" ) &
done
wait; echo all done
