Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/tasks_gpu; cd $Q
sed -i '1s/.*/# 12-20 round-2 variant VP05 of the four-field sd-.2 model: all four private-term sds .2 -> .05 (step past VP01; ledger 1175). Start = four-field restart-3 seg2 best (215,733.8)./' *VP05_F_gpu.task.stage
sed -i '1s/.*/# 12-20 round-2 variant VK15 of the four-field sd-.2 model: Allee aggregation k learned, log k ~ N(log 1.5, .3) (user: centre lower; ledger 1175). Start = four-field restart-3 seg2 best (215,733.8)./' *VK15_F_gpu.task.stage
sed -i '1s/.*/# 12-20 round-2 variant VH10 of the four-field sd-.2 model: error-field scale .5 -> .1 (raw x5 start = same correction; ledger 1175). Start = four-field restart-3 seg2 best (215,733.8)./' *VH10_F_gpu.task.stage
head -1 *VP05*.stage *VK15*.stage *VH10*.stage
