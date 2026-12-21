B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; H=$B/hmc; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; p=04_SCR_KAJR_; mkdir -p $B/inits/smc4fn $B/runs/4fn
cp -n $H/smc_dwns_run.sh $H/smc_dwns_run.sh.leader_1221
# 1) simplified-model run script
sed -e '2s|.*|# smc_4fn_run.sh OUTNAME SEED (12-21): = smc_dwns_run.sh for the SIMPLIFIED four-field model (task 04_SCR_KAJR_4FNA_F_gpu; user 12-21: replaces the leader in the pending slot)|' \
 -e 's|runs/dwns;|runs/4fn;|; s|inits/smcdwns|inits/smc4fn|g; s|KAJR_FINDWNS05_F_gpu.task$|KAJR_4FNA_F_gpu.task|; s|apc_dwns.npz|apc_4fn.npz|g; s|DWNS_|4FN_|g' $H/smc_dwns_run.sh.leader_1221 > $H/smc_4fn_run.sh
bash -n $H/smc_4fn_run.sh && diff $H/smc_dwns_run.sh.leader_1221 $H/smc_4fn_run.sh | grep '^>' | cut -c1-190
T=$J/staged/${p}4FNA_F_gpu.task; ls -l $T; grep -c '^export CODE=' $T; diff <(grep -vE '^#' $T) <(grep -vE '^#' $Q/${p}4FNA_F_gpu.task) && echo "staged task = fitted task"
# 2) dispatcher at the path the pending job calls
cat > $H/smc_dwns_run.sh.new <<'D'
#!/bin/bash
# smc_dwns_run.sh (12-21 dispatcher; leader version kept as .leader_1221): the pending jobs 3696457/3696458 call this path. User 12-21: run the
# SIMPLIFIED four-field model instead of the leader. inits/smc4fn/READY (made by hand after the reference is checked) -> smc_4fn_run.sh.
# Before READY: run the normal lanes (rest of the VI, planned fits) on this node, then stop only this job's own processes and start the sampler.
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; H=$B/hmc; J=$B/runs/jr; R=$B/inits/smc4fn/READY; LOG=$B/runs/4fn/dispatch.log; SEED=${2:?}
say(){ echo "$(date '+%m-%d %T') job $SLURM_JOB_ID $*" >> $LOG; }
desc(){ local c; for c in $(pgrep -P $1); do echo $c; desc $c; done; }
if [ ! -e $R ]; then say "not ready: lanes"
  bash $J/roll_node.sh & LP=$!
  while [ ! -e $R ]; do left=$(squeue -h -j $SLURM_JOB_ID -o %L); case "$left" in 0:*|?:??|??:??) say "job ending, never ready"; wait $LP; exit 0;; esac; sleep 60; done
  say "ready: stopping lanes"; all="$LP $(desc $LP)"
  for q in $all; do case "$(ps -o comm= -p $q)" in bash) kill -KILL $q 2>/dev/null;; esac; done      # lane shells first, so nothing restarts
  for q in $all; do kill -TERM $q 2>/dev/null; done; sleep 90; for q in $all; do kill -KILL $q 2>/dev/null; done; sleep 15
  for l in $J/locks/*/who; do [ "$(awk '{print $1}' $l 2>/dev/null)" = "$SLURM_JOB_ID" ] && rm -rf $(dirname $l); done
fi
say "start simplified model"; exec bash $H/smc_4fn_run.sh 4fn_i1 $SEED
D
bash -n $H/smc_dwns_run.sh.new && chmod 700 $H/smc_dwns_run.sh.new $H/smc_4fn_run.sh && mv $H/smc_dwns_run.sh.new $H/smc_dwns_run.sh && head -3 $H/smc_dwns_run.sh | cut -c1-120
# 3) VI chain on dependency files: mean-field 1+2 after the setup, flow 1+2 after their mean-field
sed 's/MF1/MF2/; s/mf 1"/mf 2"/; s/4fna_mf_s1/4fna_mf_s2/' $J/staged/${p}VI4FN_MF1_gpu.task > $J/staged/${p}VI4FN_MF2_gpu.task
sed 's/FL1/FL2/; s/flow 1 4fna_flow2_s1/flow 2 4fna_flow2_s2/; s/4fna_mf_s1/4fna_mf_s2/; s/4fna_flow2_s1/4fna_flow2_s2/' $J/staged/${p}VI4FN_FL1_gpu.task > $J/staged/${p}VI4FN_FL2_gpu.task
echo VI4FN_PREP > $J/dep_VI4FN_MF1; echo VI4FN_PREP > $J/dep_VI4FN_MF2; echo VI4FN_MF1 > $J/dep_VI4FN_FL1; echo VI4FN_MF2 > $J/dep_VI4FN_FL2
for x in MF1 MF2 FL1 FL2; do cp $J/staged/${p}VI4FN_${x}_gpu.task $Q/; tail -2 $Q/${p}VI4FN_${x}_gpu.task | cut -c1-330; done
cp $J/order_extra $J/order_extra.bak_1221y; sed -i -E '1s/ ?VI4FN_(MF|FL)[12]//g; 1s/VI4FN_PREP /VI4FN_PREP VI4FN_MF1 VI4FN_FL1 VI4FN_MF2 VI4FN_FL2 /' $J/order_extra; head -1 $J/order_extra | cut -c1-140
tail -3 $J/roll.log | cut -c1-120
