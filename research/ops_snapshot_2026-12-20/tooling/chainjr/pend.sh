J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
date +%H:%M; squeue -u bwa386 -p gpu-a100,gpu-a100-dev --start -o "%i %P %T %S %L" </dev/null | grep -v Held
echo "locks: $(ls $J/locks | sed 's/04_SCR_KAJR_//;s/_gpu//' | tr '\n' ' ')"
for t in FINNP05 FINON205 FINCAP05 FDEP05 HERR05 FINKXPIN ON2NS05 CAPNS05; do for A in F HO; do d=$SC/04_SCR_KAJR_${t}_${A}_gpu
 st=$(grep "${t}_${A}_gpu" $J/roll.log | grep -E "DONE|FAILED|START|END" | tail -1 | awk '{print $5}')
 echo "$t $A: ${st:-not started} $(ls -d $d/seg* 2>/dev/null | grep -vc log)seg"; done; done
