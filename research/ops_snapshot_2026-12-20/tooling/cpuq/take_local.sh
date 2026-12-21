#!/bin/bash
# take_local.sh TASK CORES : atomically claim a CPU-pool task for a local run (claims/<t>/who = local), pull its latest segment's
# best_params as the init, and run it locally with local_task2.sh (result pushed back as seg100, done marker on success).
t=$1; cores=$2; C=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/cpuq
S="ssh -S /home/breallis/.ssh/cm-tacc bwa386@ls6.tacc.utexas.edu"; Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
$S "[ ! -e $Q/done/$t ] && [ ! -e $Q/claims_gpu/$t ] && mkdir $Q/claims/$t && echo local > $Q/claims/$t/who" || { echo "$t taken or done"; exit 1; }
rd=$($S "grep ^RUNDIR= $Q/tasks/$t.task 2>/dev/null || grep ^RUNDIR= $Q/tasks_gpu/$t.task" | cut -d'"' -f2)
seg=$($S "ls -d $rd/seg*/ 2>/dev/null | sort -V | tail -1")
I=/mnt/e/Datasets/houfin/grid54/sandbox/LOCALRUN/init_$t.npz
if [ -n "$seg" ]; then rsync -a -e "ssh -S /home/breallis/.ssh/cm-tacc" bwa386@ls6.tacc.utexas.edu:${seg}best_params.npz $I || exit 1; else I=; fi
echo "$(date +%T) TAKE-LOCAL $t on $cores init ${I:-task INIT} (from ${seg:-none})" >> $C/local_tasks.log
bash $C/local_task2.sh $t cpu $cores $I
