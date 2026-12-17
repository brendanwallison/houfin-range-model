#!/bin/bash
# c2move2.sh (12-08, login node, nohup): move the CAND2 posterior's coordinator at a chosen STAGE BOUNDARY (not at the leg's end).
# Why: pws9 checks --hmc_hours only before starting a stage, so a leg whose slot ends mid-stage loses that whole stage when the slot
# kills it. Moving right after a boundary loses nothing; ranks on nodes whose slot ends later are recomputed by rank 0 (pws8/9
# fallback, same per-particle keys).
# Usage: c2move2.sh TRIGGER_STAGES NEWCNODE "REMOTE_ROSTER"   e.g. c2move2.sh 11 v330-024 "v330-012:0,c315-001:0,c315-001:1,c315-001:2"
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/gpuq; F=$B/runs/final; H=$B/hmc; R1=$F/SMC_CAND2_r1
L=$F/c2one_switch.log; log() { echo "$(date '+%m-%d %T') move2: $*" >> $L; }
TS=${1:?trigger stage count}; NC=${2:?new coordinator}; RW=${3:?remote roster}
OC=$(cat $F/c2_cnode)
log "armed: when r1 has >= $TS completed stages, coordinator $OC -> $NC, remotes $RW"
while [ $(grep -c '"stage": "smc_stage"' $R1/smc_trace.jsonl) -lt $TS ]; do
  [ -f $R1/smc_final.npz ] && { log "r1 finished; nothing to do"; exit 0; }
  [ -f $R1/PROD_FAILED ] && { log "PROD_FAILED; abort"; exit 2; }
  sleep 20
done
sleep 45
log "boundary: r1 has $(grep -c '"stage": "smc_stage"' $R1/smc_trace.jsonl) stages; moving"
NJ=$(squeue -u $USER -h -t R -w $NC -o %i | head -1); [ -n "$NJ" ] || { log "no running job on $NC; abort (old leg keeps running)"; exit 2; }
# stop the old leg without its requeue trap, then every r1 rank everywhere
ssh -o BatchMode=yes $OC "pkill -KILL -u \$USER -f '[c]2one_run.sh'; pkill -u \$USER -f '[n]vidia-smi --query-gpu=timestamp'"
for h in $(squeue -u $USER -h -t R -o %N | sort -u); do ssh -o BatchMode=yes $h "bash $H/killdir.sh $R1 > /dev/null 2>&1; pkill -KILL -u \$USER -f '[l]aplace_fit_smc_pws9.py'"; done
log "old leg stopped"
rm -f $R1/run.lock $G/pending/a_00000_01_c2one.sh
for d in $G/mvlock_${OC}_*; do [ -d "$d" ] && grep -q '^c2one' $d/who 2>/dev/null && rm -rf $d; done
# new coordinator node: drop its holder; remote hosts: make sure a holder keeps their GPUs out of the gpuq
ssh -o BatchMode=yes $NC "pkill -u \$USER -f '[h]older_c2.sh'"; sleep 3
for d in $G/mvlock_${NC}_*; do [ -d "$d" ] && grep -qE '^holder_c2|^c2one' $d/who 2>/dev/null && rm -rf $d; done
for h in $(echo $RW | tr ',' '\n' | cut -d: -f1 | sort -u); do
  ssh -o BatchMode=yes $h "pgrep -u \$USER -f '[h]older_c2.sh' > /dev/null || setsid nohup bash $H/holder_c2.sh > /dev/null 2>&1 < /dev/null &"
done
sleep 20
echo $NC > $F/c2_cnode; echo "$RW" > $F/c2_remote; log "c2_cnode $NC (job $NJ), c2_remote $RW"
ssh -o BatchMode=yes $NC "cd \$HOME; SLURM_JOB_ID=$NJ setsid nohup bash $H/c2one_run.sh > $F/c2one_direct.out 2>&1 < /dev/null &" && log "coordinator started on $NC (job $NJ)"
