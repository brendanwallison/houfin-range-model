B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr
grep -nE "OV|overlay|^export|^INIT|sigma0" $Q/tasks_gpu/04_SCR_KAJR_FINSD05_F_gpu.task | cut -c1-300
ls -d $B/code_cand7jr5_fin* ; ls $B/ov* $B/overlays 2>/dev/null | grep -i fin | head
echo == queue; ls $J/locks; ls $J/failed_* 2>/dev/null; squeue -u bwa386 -o "%i %P %T %M %L %N" </dev/null
