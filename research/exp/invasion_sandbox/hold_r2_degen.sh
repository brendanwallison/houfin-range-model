#!/bin/bash
# 11-29 11:25: W3_R2's particle population is degenerate (79/128 copies of one frozen point, U 325.05, |u|^2 800.6; step size .003,
# accept .33). Hold its continuation (reversible) so no slot resumes it until the cause is understood; W3_R1 (healthy) is left to
# the queue, where slot D picks it when its holder releases. Exits after holding, or at 14:00.
G=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/gpuq; F=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/final
L=$F/handover.log; log() { echo "$(date '+%m-%d %T') [hold_r2] $*" >> $L; }
mkdir -p $G/held_degenerate; log "start: will hold W3_R2's continuation (degenerate population)"
T1=$(date -d '2026-11-29 14:00' +%s)
while [ $(date +%s) -lt $T1 ]; do
  for f in $G/pending/a_00001_smc_W3_R2_cont.sh $G/pending/a_00000_01_smc_W3_R2_2node.sh; do
    [ -f $f ] && mv $f $G/held_degenerate/$(basename $f) && { log "held $(basename $f)"; exit 0; }
  done
  sleep 20
done
log "no W3_R2 continuation seen by 14:00"
