# queue the simplified model's mean-field when its setup is done, then the flow when the mean-field is done
S="ssh -n -o BatchMode=yes -S $HOME/.ssh/cm-tacc tacc"; B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; p=04_SCR_KAJR_; V=/scratch/07980/bwa386/houfin_vi/runs
step(){ # prerequisite file, task, insert after
 until $S "test -s $1" 2>/dev/null; do sleep 45; done; sleep 20
 $S "cp $J/staged/${p}$2_gpu.task $Q/ && (grep -q '$2 ' $J/order_extra || sed -i '1s/$3 /$3 $2 /' $J/order_extra); head -1 $J/order_extra | cut -c1-90"; echo "$(date +%T) queued $2"; }
step $V/4fna_prep/vi_prep.json VI4FN_MF1 VI4FN_PREP; step $V/4fna_mf_s1/result.json VI4FN_FL1 VI4FN_MF1
