B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; A=$B/code_cand7jr5_finherr/src/model/age_fields.py; OVD=$B/refit1202/finch/scr/ov
m=$(md5sum $A | cut -d' ' -f1); echo "tacc age_fields $m"
if [ "$m" = cbda6622256f123c3f87f4e930062401 ]; then cp $A $A.bak_1219k && cp $B/inits/age_fields_herrnosplit.py $A && echo patched; elif [ "$m" = dbe917c61529db7d797843d4b4c17871 ]; then echo already; else echo MISMATCH; fi
md5sum $B/inits/init_c270final_x2.npz
cd $OVD; for h in "" HO_; do python3 $B/inits/mk_k02.py OV_SCR_ddLw_c22_litad100_${h}KA_mv_FP_jr_fin.json OV_SCR_ddLw_c22_litad100_${h}KA_mv_FP_jr_fink02.json; done
cd $J/staged
sed -i 's#inits/init_c270final.npz"#inits/init_c270final_x2.npz"#' 04_SCR_KAJR_HERRC270S25_F_gpu.task
sed -i '1s/^/# 12-19 S25 start changed to HERRC270 F final with raw error coefficients x2 (same correction; halved start had oor 2.08e6, row 1151)\n/' 04_SCR_KAJR_HERRC270S25_F_gpu.task
for p in F HO; do sed -e 's/HERRC270SPL0/HERRC270K02/g' -e 's/jr_finspl0/jr_fink02/g' 04_SCR_KAJR_HERRC270SPL0_${p}_gpu.task > 04_SCR_KAJR_HERRC270K02_${p}_gpu.task
 sed -i '1s/.*/# 12-19 user (yes to capacity-tie test, row 1151): HERRC270K02 = HERRC270 with capacity private-term deviation sd 1.0 -> 0.2 (ov jr_fink02; split readout kept); F start = HERRC270 F final; HO from own F final/' 04_SCR_KAJR_HERRC270K02_${p}_gpu.task; done
for t in HERRC270S25 HERRC270SPL0 HERRC270K02; do for p in F HO; do f=04_SCR_KAJR_${t}_${p}_gpu.task; echo "$f: $(grep -E '^(OV|INIT|RUNDIR)=' $f | sed 's#/work/07980/bwa386/ls6/houfin/research/takeover_claude/##g; s#/scratch/07980/bwa386/houfin_cpuq/SCR/##' | tr '\n' ' ') scale=$(grep -o 'HERR_SCALE=[0-9.]*' $f)"; done; done
