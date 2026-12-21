#!/bin/bash
# rp_local.sh TASK CORES UNIT_TO_PREEMPT LOCALRUN_TO_RENAME : when the restricted-presence fit task appears on TACC (written by
# restrict_post.sh), pre-empt a lower-priority local fit on CORES (renamed aborted_preempt_*) and run the RP task locally there,
# unless a TACC lane/GPU slot has already claimed it.
t=$1; cores=$2; unit=$3; lr=$4
C=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/cpuq
S="ssh -S /home/breallis/.ssh/cm-tacc bwa386@ls6.tacc.utexas.edu"; Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
until $S "ls $Q/tasks/$t.task $Q/tasks_gpu/$t.task 2>/dev/null | grep -q ." ; do sleep 120; done
if ! $S "[ ! -e $Q/claims_gpu/$t ] && [ ! -e $Q/done/$t ] && mkdir $Q/claims/$t && echo local > $Q/claims/$t/who"; then echo "$(date +%T) $t already taken on TACC"; exit 0; fi
systemctl --user stop $unit; sleep 3; R=/mnt/e/Datasets/houfin/grid54/sandbox/LOCALRUN; [ -e $R/$lr ] && mv $R/$lr $R/aborted_preempt_$lr
# give the pre-empted task back to the TACC queue
$S "B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; rm -rf $Q/claims_gpu/$lr; printf '#!/bin/bash\nexport XLA_PYTHON_CLIENT_MEM_FRACTION=.45\nbash $Q/gpu_task3.sh $lr\necho rc \$? \$(date)\n' > \$B/runs/gpuq/pending/a_$lr.sh"
echo "$(date +%T) RP local $t on $cores (pre-empted $lr)" >> $C/local_tasks.log
bash $C/local_task2.sh $t cpu $cores /mnt/e/Datasets/houfin/grid54/sandbox/POOL_FINAL/05_ARMX_mgmt_cut/best_params.npz
