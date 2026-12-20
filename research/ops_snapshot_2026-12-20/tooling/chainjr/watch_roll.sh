# exits on: any dev-job start, DONE / FAILED / SCREEN / resubmit / nonzero rc line in roll.log, or no claude_roll job queued while work remains
S="ssh -o BatchMode=yes -S $HOME/.ssh/cm-tacc tacc"; L=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/roll.log
n0=$($S "wc -l < $L 2>/dev/null || echo 0" </dev/null)
while true; do
  sleep 300
  n=$($S "wc -l < $L 2>/dev/null || echo 0" </dev/null) || continue
  if [ "$n" != "$n0" ]; then
    new=$($S "tail -n +$((n0+1)) $L" </dev/null); n0=$n
    if echo "$new" | grep -q "rolldev job start\|DONE\|FAILED\|SCREEN\|resubmit\|rc [1-9]"; then echo "$new" | tail -20; exit 0; fi
  fi
  q=$($S "squeue -u bwa386 -h -n claude_roll -o '%i %T'" </dev/null)
  [ -z "$q" ] && { echo "NO claude_roll job in queue"; $S "tail -5 $L" </dev/null; exit 0; }
done
