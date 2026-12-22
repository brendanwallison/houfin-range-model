#!/bin/bash
# night_4fn.sh (12-21, ledger 1276): wait for both 4FN flows -> pull draws -> flow-moment reference -> mean init (checks) + spread check in parallel
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; V=/mnt/e/Datasets/houfin/grid54/sandbox/VI_4FN; R=/scratch/07980/bwa386/houfin_vi/runs
c="for s in 1 2; do d=$R/4fnc_flow2_s\$s; echo \"s\$s \$( [ -f \$d/result.json ] && echo done || echo no) \$( [ -f \$d/FAILED ] && echo FAILED )\"; done"
for i in $(seq 1 100); do o=$(ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc "$c" 2>&1); echo "$(date +%T) $o" | tr '\n' ' '; echo
  echo "$o" | grep -q FAILED && { echo FLOWFAILED; exit 1; }; [ $(echo "$o" | grep -c ' done') -eq 2 ] && break; sleep 300; done
[ $(echo "$o" | grep -c ' done') -eq 2 ] || { echo TIMEOUT; exit 1; }
for s in 1 2; do mkdir -p $V/4fnc_flow2_s$s; for f in draws.npz result.json; do scp -q -o ControlPath=~/.ssh/cm-tacc tacc:$R/4fnc_flow2_s$s/$f $V/4fnc_flow2_s$s/ || { echo PULLFAIL $s $f; exit 1; }; done; cat $V/4fnc_flow2_s$s/result.json | tr -d '\n '; echo; done
cd $S/herr; /home/breallis/houfin/venv/bin/python mk_flowmom_4fn.py 4FN_flowmom_mean.npz 4FN_mass.npz 4fnc_flow2_s1 4fnc_flow2_s2 || exit 1
FF_CORES=23-26 bash run_mki_4fn.sh 4FN_flowmom_mean.npz flowmean > $V/night_mki.log 2>&1 & p1=$!
FF_CORES=27-30 bash run_4fn.sh $S/herr/spread_4fn.py spread_flow.json 4fnc_flow2_s1 4fnc_flow2_s2 > $V/night_spread.log 2>&1 & p2=$!
wait $p1; r1=$?; wait $p2; r2=$?
grep -E "verify|round trip|wrote" $V/night_mki.log; grep -vE "^\s|Traceback|RuntimeError|ERROR:|stage" $V/night_spread.log | tail -8
echo "NIGHTDONE mki rc $r1 spread rc $r2"
