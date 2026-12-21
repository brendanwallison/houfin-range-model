B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; DN=$B/runs/cpuq/done
SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; F=$SCR/04_SCR_KAJR_HERRC270SPL0K02_F_gpu; H=$SCR/04_SCR_KAJR_HERRC270SPL0K02_HO_gpu
python3 -c "import json;print(json.load(open('$F/stalled_1220/seg1/result.json'))['objective'])" 2>/dev/null || ls $F/stalled_1220
mkdir -p $F/stalled_1220b $H/stalled_1220b
mv $F/seg1 $F/seg1.log $F/seg2 $F/seg2.log $F/final_best_params.npz $F/stalled_1220b/ 2>/dev/null
mv $H/seg* $H/final_best_params.npz $H/stalled_1220b/ 2>/dev/null
rm -f $DN/04_SCR_KAJR_HERRC270SPL0K02_F_gpu $DN/04_SCR_KAJR_HERRC270SPL0K02_HO_gpu
NEWINIT=$F/stalled_1220/final_best_params.npz; [ -f $NEWINIT ] || NEWINIT=$F/stalled_1220/seg1/best_params.npz; ls -la $NEWINIT
for d in $J/staged $Q; do sed -i "s#^INIT=.*#INIT=\"$NEWINIT\"#" $d/04_SCR_KAJR_HERRC270SPL0K02_F_gpu.task; grep '^INIT' $d/04_SCR_KAJR_HERRC270SPL0K02_F_gpu.task; done
echo 11 > $F/perturb_next; ls $F
