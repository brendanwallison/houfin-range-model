Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/tasks_gpu
for t in VP01 VK2 VH25 VALL; do echo "== $t"; grep -E "OV|HOUFIN_(ALLEE|HERR_SCALE|SPLIT)|INIT" $Q/04_SCR_KAJR_HERRC270K02${t}_F_gpu* | cut -c1-220; done
echo == main; grep -E "OV|SPLIT" $Q/04_SCR_KAJR_HERRC270SPL0K02_F_gpu* | cut -c1-220
