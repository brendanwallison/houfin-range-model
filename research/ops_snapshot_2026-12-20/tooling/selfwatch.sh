#!/bin/bash
# exits (re-invoking Claude) on: new roll.log lines, squeue change, any GPU at 0% on two consecutive polls, new local rf_/ro_ results
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
snap(){ ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc bash -s < $SP/selfwatch_remote.sh 2>/dev/null; }
S0=$(snap); [ -z "$S0" ] && { echo "EVENT: TACC unreachable (control socket down?)"; exit 0; }
R0=$(echo "$S0" | awk '/^ROLL/{print $2}'); Q0=$(echo "$S0" | grep '^SQ' | sed 's/ [0-9:]*;/;/g')
L0=$(ls $X | grep -E '^(rf|ro)_' | grep -vE '^rf_fd_' | sort | md5sum); idle_prev=""; idle_n=0
while sleep 120; do
  S=$(snap); [ -z "$S" ] && { echo "EVENT: TACC unreachable"; exit 0; }
  R=$(echo "$S" | awk '/^ROLL/{print $2}')
  if [ "$R" != "$R0" ]; then echo "EVENT: roll.log new lines:"; ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc "tail -n $((R-R0)) $J/roll.log | cut -c1-220" </dev/null; exit 0; fi
  Q=$(echo "$S" | grep '^SQ'); if [ "$(echo "$Q" | awk -F';' '{for(i=1;i<=NF;i++){split($i,a," "); printf "%s %s;",a[1],a[2]}}')" != "$(echo "$Q0" | awk -F';' '{for(i=1;i<=NF;i++){split($i,a," "); printf "%s %s;",a[1],a[2]}}')" ]; then echo "EVENT: squeue changed: $Q0 -> $Q"; exit 0; fi
  idle=$(echo "$S" | awk '/^GPU/{n=split($3,u,","); for(i=1;i<=n;i++) if(u[i]=="0") printf "%s:gpu%d ", $2, i-1}')
  if [ -n "$idle" ] && [ "$idle" = "$idle_prev" ]; then idle_n=$((idle_n+1)); else idle_n=0; fi; idle_prev=$idle
  if [ $idle_n -ge 7 ]; then echo "EVENT: GPU idle 16 min: $idle"; exit 0; fi
  L=$(ls $X | grep -E '^(rf|ro)_' | grep -vE '^rf_fd_' | sort | md5sum); if [ "$L" != "$L0" ]; then echo "EVENT: new local result files:"; ls -t $X | grep -E '^(rf|ro)_' | head -4; exit 0; fi
done
