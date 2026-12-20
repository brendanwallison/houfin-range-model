cd /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/chainjr || exit 1
J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc "cp -p $J/chain.sh $J/chain.sh.screen1216" </dev/null
for f in roll.sh chain.sh roll_node.sh rolldev.slurm; do ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc "cat > $J/$f" < $f || exit 1; done
ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc bash -s <<'R'
J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; cd $J; SLURM_JOB_ID=0; . ./roll.sh
for x in $ORDER; do printf "%-9s ready=%s blocked=%s\n" $x $(ready $x && echo y || echo n) $(blocked $x && echo y || echo n); done
remaining && echo "remaining: yes"; ls $J/locks; ls $J/roll.log 2>/dev/null
squeue -u bwa386 -h -o "%i %P %T" | head
R
