S="ssh -o BatchMode=yes -S $HOME/.ssh/cm-tacc"; B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
scp -o BatchMode=yes -o ControlPath=$HOME/.ssh/cm-tacc /mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/init_fin2_KAJR.npz tacc:$B/inits/
$S tacc bash -s <<'R'
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/cpuq/tasks_gpu; ST=$B/runs/jr/staged
ls /scratch/07980/bwa386/houfin_cpuq/SCR/ | grep BNS
for f in $G/04_SCR_KAJR_BNS_F_gpu.task $ST/04_SCR_KAJR_FIN*_F_gpu.task; do sed -i -e 's#inits/init_fin_KAJR.npz#inits/init_fin2_KAJR.npz#' -e '1i # 12-17 start changed to BOTH F final + natk_shape_z 0 (init_fin2): the NSHF+BOTH mix scored BBS +11,435 (ledger 1062)' $f; grep -H "^INIT" $f; done
R
