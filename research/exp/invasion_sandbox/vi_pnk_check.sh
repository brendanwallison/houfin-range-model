#!/bin/bash
# vi_pnk_check.sh [SKIP_TAG] (12-04): requeue vi_task_pnk.sh runs lost to a slot SIGKILL (no shell trap ran). A run is lost when
# $OUT/requeue_task.sh exists, no done marker (result.json / vi_prep.json), no FAILED, $OUT/heartbeat older than 15 min, and no
# pending task of that name. Prints what it did. Safe to run anywhere, any time (login node, watcher, every vi_task_pnk.sh start).
G=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/gpuq; VR=/scratch/07980/bwa386/houfin_vi
for OUT in $VR/runs/pnk_*; do
  [ -f $OUT/requeue_task.sh ] || continue; TAG=$(basename $OUT); [ "$TAG" = "${1:-}" ] && continue
  { [ -f $OUT/result.json ] || [ -f $OUT/vi_prep.json ] || [ -f $OUT/FAILED ]; } && continue
  [ -f $OUT/heartbeat ] || continue                      # never started: its pending/running file is still the live copy
  [ -n "$(find $OUT/heartbeat -mmin -15)" ] && continue   # alive
  TN=$(cat $OUT/requeue_name); [ -f $G/pending/$TN ] && continue
  cp $OUT/requeue_task.sh $G/pending/$TN
  echo "$(date '+%m-%d %T') $(hostname -s) $TAG requeued (heartbeat stale, no done marker)" | tee -a $VR/vi.log
done
