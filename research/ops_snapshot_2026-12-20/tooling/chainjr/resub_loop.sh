# local: compute nodes cannot submit on LS6 (submit-host check), so keep one rolling dev job PENDING behind the running one (12-17: user asked to stay queued).
S="ssh -o BatchMode=yes -S $HOME/.ssh/cm-tacc tacc"; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
while true; do
  [ -e /mnt/e/Datasets/houfin/grid54/sandbox/ROLL/STOP ] && exit 0
  q=$($S "squeue -u bwa386 -h -n claude_roll -t PENDING -o %i" </dev/null) || { sleep 300; continue; }
  if [ -z "$q" ]; then
    r=$($S "cd $J && [ ! -e STOP ] && bash -c '. ./roll.sh; remaining && echo yes'" </dev/null)
    if [ "$r" = yes ]; then echo "$(date +%T) submit: $($S "cd $J && sbatch rolldev.slurm 2>&1 | tail -1" </dev/null)"; else echo "$(date +%T) nothing left or STOP"; exit 0; fi
  fi
  sleep 300
done
