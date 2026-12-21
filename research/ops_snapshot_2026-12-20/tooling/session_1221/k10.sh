B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr
echo "stopped 12-20 22:55: learned-k line does not soften the knife edge (ledger 1175); lane given to ZSMOOTH5" > $B/runs/cpuq/done/04_SCR_KAJR_HERRC270K02VK2_F_gpu
sed -i '1s/ HERRC270K02VK2_F / /' $J/order_extra; head -1 $J/order_extra | cut -c1-120
ssh -o StrictHostKeyChecking=no c301-004 "kill 322884"; sleep 90
tail -4 $J/roll.log | cut -c1-200
ssh -o StrictHostKeyChecking=no c301-004 "nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader"
