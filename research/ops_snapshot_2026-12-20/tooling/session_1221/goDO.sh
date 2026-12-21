B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; p=04_SCR_KAJR_; O=$B/refit1202/finch/scr/ov
$B/../../venv/bin/python - <<P 2>/dev/null || /work/07980/bwa386/ls6/houfin/venv/bin/python - <<P2
raise SystemExit(1)
P
import json
o=json.load(open('$O/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_finspl0k02.json')); g=o['population_model']['leaver_gm_ratio']; print(g); g['sd']=0.1
json.dump(o,open('$O/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_4fndo.json','w'),indent=1)
P2
cmp -s $O/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_finspl0k02.json $O/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_4fndo.json && echo SAME
sed -e "1s|.*|# 12-21 4FNDO F (row 1241) = simplified model + tighter juvenile/adult leaver-distance prior (leaver_gm_ratio sd .5 -> .1, mean 1.2); start = 4FNC_F final|" -e 's|_finspl0k02.json|_4fndo.json|' -e "s|^INIT=.*|INIT=\"$SCR/${p}4FNC_F_gpu/final_best_params.npz\"|" -e "s|/${p}4FNC_F_gpu\"\$|/${p}4FNDO_F_gpu\"|" $Q/${p}4FNC_F_gpu.task > $J/staged/${p}4FNDO_F_gpu.task
bash -n $J/staged/${p}4FNDO_F_gpu.task; diff $Q/${p}4FNC_F_gpu.task $J/staged/${p}4FNDO_F_gpu.task | grep '^>' | cut -c1-170
