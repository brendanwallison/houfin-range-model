#!/bin/bash
# 12-15 timing probe: mixture arm, 3 L-BFGS iterations, MT off/on x 8/16 threads (cores 8-11,13-31 only)
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; O=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
TL=$O/fitprobe_threads.log
sampler() { while true; do for t in imxfp_off8 imxfp_on8 imxfp_off16 imxfp_on16; do for p in $(ps -eo pid,args | grep "run_$t " | grep python | grep -v grep | awk '{print $1}'); do echo "$(date +%T) $t pid $p nlwp $(ps -o nlwp= -p $p)" >> $TL; done; done; sleep 30; done; }
sampler & SPID=$!
run() { bash $D/intromix_run.sh $1 $2 $3 IMX_RUNNER=runrf_jvp_mt.sh RF_MT=$4 IMX_CODE=code_cand7jr5_flm4 IMX_STAGES=fit RF_FIT_ITERS=3 HOUFIN_INTRO_MIX=1 HOUFIN_INTRO_MIX_END=1; }
run imxfp_off8 8-11,13-16 8 0 & P1=$!; sleep 15; run imxfp_on8 17-24 8 1 & P2=$!; wait $P1 $P2
echo round1 done
run imxfp_off16 8-11,13-24 16 0
run imxfp_on16 8-11,13-24 16 1
kill $SPID; echo probe done
