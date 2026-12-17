#!/bin/bash
# smc_pnk_pilot_cont.sh WHICH STAGES (12-06): continue an SMC pilot (WHICH = pilot | pilot2) to STAGES total stages once its previous
# leg has stopped cleanly (PILOT_DONE present). If the pilot is still running (no PILOT_DONE, no PILOT_FAILED), requeue self after
# 60 s, so the same SMC state is never run twice (a newly started slot could otherwise pick this up mid-leg). Resume is from
# smc_state.npz (smoke-tested 12-06). PILOT_FAILED -> do nothing (needs a look).
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/gpuq; H=$B/hmc
W=${1:?}; NS=${2:?}; OUT=$B/runs/final/SMC_PNK_$W; S=$H/smc_pnk_${W}.sh; TN=a_00002_smc_pnk_${W}_cont.sh
[ -f $OUT/PILOT_FAILED ] && { echo "pilot $W failed; not continuing"; exit 0; }
if [ ! -f $OUT/PILOT_DONE ]; then sleep 60; printf '#!/bin/bash\nbash %s/smc_pnk_pilot_cont.sh %s %s\n' $H $W $NS > $G/pending/zz_${TN}; exit 0; fi   # z_ sorts last: a waiting continuation never blocks another task
n=$(grep -c '"stage": "smc_stage"' $OUT/smc_trace.jsonl)
[ "$n" -ge "$NS" ] && { echo "pilot $W already has $n stages"; exit 0; }
mv $OUT/PILOT_DONE $OUT/PILOT_DONE_leg_$n
SMC_PILOT_STAGES=$NS bash $S
