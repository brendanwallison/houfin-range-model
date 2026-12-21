B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; OV=$B/refit1202/finch/scr/ov
python3 $B/inits/mk_kf1.py $OV/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_finspl0k02.json $OV/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_finkf1.json
cd $Q
sed 's/HERRC270K02VP01/HERRC270K02VKF1/g; s/jr_finp01.json/jr_finkf1.json/' 04_SCR_KAJR_HERRC270K02VP01_F_gpu.task > 04_SCR_KAJR_HERRC270K02VKF1_F_gpu.task.stage
sed -i '1s/.*/# 12-20 variant VKF1 of the four-field sd-.2 model: Allee aggregation k fixed 3 -> 1 (user 12-20 "why not try fixing k at 1"; ledger 1175). Start = four-field restart-3 seg2 best (215,733.8)./' 04_SCR_KAJR_HERRC270K02VKF1_F_gpu.task.stage
grep -oE "HOUFIN_ALLEE[A-Z_]*=[0-9.]+|HOUFIN_HERR_SCALE=[0-9.]+|jr_fin[a-z0-9]+\.json|INIT=\"[^\"]*\"|HERRC270K02V[A-Z0-9]+" 04_SCR_KAJR_HERRC270K02VKF1_F_gpu.task.stage | sort | uniq -c
grep -c '"aggregation_k": 1.0' $OV/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_finkf1.json
