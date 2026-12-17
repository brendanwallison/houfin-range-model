#!/bin/bash
# switch_r1_v9.sh (11-29, user-approved fix): move W3_R1 from pws8 to pws9 (SMC_COV_DEDUP=1 + delayed rejection) at a stage boundary.
#  0. wait for runs/final/fix_v9.env (the DR settings chosen from the DIAG_DR_W3 test, e.g. "SMC_DR_K=5 SMC_DR_LMAX=80")
#  1. wait until W3_R1's trace gains a new smc_stage line beyond the count at start (current stage finished, state saved)
#  2. queue a hold task (sorts first) so slot D's loop parks while the continuation is swapped
#  3. TERM W3_R1's python on its node; its wrapper requeues a pws8 continuation and exits; slot D's loop takes the hold task
#  4. withdraw the pws8 continuation; write the pws9 continuation under the same name (tmp + mv); release the hold
#  5. verify the restart (smc.log start line after the swap)
# If W3_R1 has not reached a new stage by 20:00 the script does nothing and exits.
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/gpuq; F=$B/runs/final; H=$B/hmc; T=$F/SMC_W3_R1
L=$F/handover.log; log() { echo "$(date '+%m-%d %T') [switch_r1_v9] $*" >> $L; }
nst() { grep -c '"stage": "smc_stage"' $T/smc_trace.jsonl; }
N0=$(nst); log "start: W3_R1 at $N0 stages; waiting for fix_v9.env and stage $((N0 + 1))"
TEND=$(date -d '2026-11-29 20:00' +%s)
while [ ! -f $F/fix_v9.env ]; do [ $(date +%s) -gt $TEND ] && { log "no fix_v9.env by 20:00; nothing done"; exit 1; }; sleep 30; done
DRENV=$(cat $F/fix_v9.env); log "fix settings: $DRENV"
while [ $(nst) -le $N0 ]; do [ $(date +%s) -gt $TEND ] && { log "no new stage by 20:00; nothing done"; exit 1; }; sleep 15; done
log "stage $(nst) finished (b $(tail -50 $T/smc_trace.jsonl | grep '"smc_stage"' | tail -1 | grep -o '"b": [0-9.]*')); switching"
rm -f $F/v9_swap_done
printf '#!/bin/bash\n# hold slot loop while W3_R1 continuation is swapped to pws9\nfor i in $(seq 1 90); do [ -f %s/v9_swap_done ] && exit 0; sleep 10; done\n' $F > /tmp/hold_v9.sh
mv /tmp/hold_v9.sh $G/pending/a_00000_00_hold_v9.sh
read oj oh < $T/run.lock; log "W3_R1 runs in job $oj on $oh"
ssh -o BatchMode=yes $oh "pkill -TERM -u $USER -f 'laplace_fit_smc_pws8.py .*SMC_W3_R1/launch_'" && log "TERM sent to W3_R1 python on $oh"
for i in $(seq 1 60); do [ -f $G/pending/a_00001_smc_W3_R1_cont.sh ] && break; sleep 5; done
if [ ! -f $G/pending/a_00001_smc_W3_R1_cont.sh ]; then log "pws8 continuation did not appear within 5 min; releasing hold, check by hand"; touch $F/v9_swap_done; exit 2; fi
mv $G/pending/a_00001_smc_W3_R1_cont.sh $G/withdrawn/a_00001_smc_W3_R1_cont.pws8_$(date +%s).sh && log "pws8 continuation withdrawn"
ENVS="SMC_WORKER_TOL=1e-3 SMC_KFINAL=8 SMC_MOVE=hmc SMC_JMIN=1 SMC_REWHITEN=1 SMC_PRECOND_GROUPS=w_scale_raw SMC_PRECOND_SCALE=0.5 SMC_CODE=$B/code_scr1128 SMC_H0=.005 SMC_N=128 SMC_K=2 SMC_POCKETS=$B/hmc/pockets_wks.json SMC_REF_MODE=1 SMC_LF=40 SMC_ESS=.8 SMC_FIX_TAIL=cbc_counts[3],natal.gamma_raw,natal.g_adult SMC_REF_MAXITER=3000 SMC_COV_DEDUP=1 SMC_DR=1 $DRENV"
printf '#!/bin/bash\n# 11-29 switch: W3_R1 continuation on pws9 (SMC_COV_DEDUP=1, delayed rejection)\n%s bash %s/hmc/smc_task2_final9.sh W3_R1 /scratch/07980/bwa386/houfin_cpuq/MV/04_S300_RO1_LEFF_gpu %s/code_pws1122/ov/OV_SCR1125_IFDKW1_LEFF.json 701 44\n' "$ENVS" $B $B > /tmp/r1_v9.sh
bash -n /tmp/r1_v9.sh || { log "new task syntax error; releasing hold"; touch $F/v9_swap_done; exit 3; }
mv /tmp/r1_v9.sh $G/pending/a_00001_smc_W3_R1_cont.sh && log "pws9 continuation queued"
touch $F/v9_swap_done; log "hold released"
for i in $(seq 1 60); do grep -q "SMC W3_R1 start" <(tail -3 $H/logs/smc.log) && grep -q pws9 <(ps -u $USER -o cmd 2>/dev/null; ssh -o BatchMode=yes $oh "ps -u $USER -o cmd") && break; sleep 10; done
log "after swap: $(tail -1 $H/logs/smc.log | cut -c1-160)"
