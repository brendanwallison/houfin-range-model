set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr
squeue -h -j 3685334 -o "%T" | grep -q PENDING || { echo "3685334 NOT PENDING - abort"; exit 1; }
cp -p $J/chain.sh $J/chain.sh.bak1216
cat > $J/chain.sh <<'CH'
# chain GPU ARM : F task then HO task on one GPU; HO INIT = F RUNDIR/final_best_params.npz, copied here from the last F segment
# 12-16 screen gate: if $B/runs/jr/screen_ARM exists, stop after the F task (cap set in the task) and log; no HO.
chain(){ g=$1; a=$2; F=04_SCR_KAJR_${a}_F_gpu; H=04_SCR_KAJR_${a}_HO_gpu
  export CUDA_VISIBLE_DEVICES=$g
  bash $Q/gpu_task_j.sh $F > $B/runs/jr/chain_$F.log 2>&1
  [ -e $Q/done/$F ] || { echo "$(date +%T) $a F not done, HO skipped" >> $B/runs/jr/chain.log; return 1; }
  last=$(ls -d $SC/$F/seg[0-9]* | sort -V | tail -1)
  if [ -e $B/runs/jr/screen_$a ]; then echo "$(date +%T) $a SCREEN done ($last) $(head -c 120 $last/result.json)" >> $B/runs/jr/chain.log; return 0; fi
  [ -e $SC/$F/final_best_params.npz ] || cp -p $last/best_params.npz $SC/$F/final_best_params.npz
  echo "$(date +%T) $a F done ($last) -> HO" >> $B/runs/jr/chain.log
  bash $Q/gpu_task_j.sh $H > $B/runs/jr/chain_$H.log 2>&1
  echo "$(date +%T) $a HO exit $?" >> $B/runs/jr/chain.log; }
CH
for a in SPL0 AMP5 AMP5C; do touch $J/screen_$a; f=$Q/tasks_gpu/04_SCR_KAJR_${a}_F_gpu.task; sed -i 's/^MAXIT="3000"/MAXIT="1000"/' $f; grep '^MAXIT' $f; done
bash -n $J/chain.sh && echo syntax ok; ls $J/screen_*
grep -h "MAXIT" $Q/tasks_gpu/04_SCR_KAJR_{MIX,NSH,SD05,BOTH}_F_gpu.task
echo == queue; squeue -u bwa386 -o "%.10i %.16P %.14j %.8T %.10l %.20S %R"
echo == partitions; sinfo -o "%P %a %D %T" | grep -i "gpu"
echo == dev limits; sacctmgr -n show qos format=name,maxwall,maxtrespu%30,maxjobspu 2>/dev/null | grep -i "dev\|a100\|h100" | head
