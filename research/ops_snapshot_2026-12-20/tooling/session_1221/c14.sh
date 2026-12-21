set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; ST=$B/runs/jr/staged; OV=$B/refit1202/finch/scr/ov
mkdir -p $ST
python3 - <<'P'
import json
OV='/work/07980/bwa386/ls6/houfin/research/takeover_claude/refit1202/finch/scr/ov/'
for s,d in [('OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_fin.json','OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_finspl0.json'),('OV_SCR_ddLw_c22_litad100_HO_KA_mv_FP_jr_fin.json','OV_SCR_ddLw_c22_litad100_HO_KA_mv_FP_jr_finspl0.json')]:
    x=json.load(open(OV+s)); x['population_model']['readout']['split']=False
    x['population_model']['_c270spl0_comment']='12-19 user: coarse error field without the split readout (readout.split false)'
    json.dump(x,open(OV+d,'w'),indent=1); print(d)
P
FIN=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270_F_gpu/final_best_params.npz
H="# 12-19 user (capacity floats once the coarse field makes Plains cells sinks, ledger 1149):"
# S25
{ echo "$H HERRC270S25 = HERRC270 at error scale .25; F start = HERRC270 F final (same raw coefficients, half the field); HO from own F final"; sed -e 's/HOUFIN_HERR_SCALE=0.5/HOUFIN_HERR_SCALE=0.25/g' -e "s|INIT=\"$B/inits/init_herrc270z.npz\"|INIT=\"$FIN\"|" -e 's/SCR_KAJR_HERRC270_F_/SCR_KAJR_HERRC270S25_F_/g' $Q/04_SCR_KAJR_HERRC270_F_gpu.task; } > $ST/04_SCR_KAJR_HERRC270S25_F_gpu.task
{ echo "$H HERRC270S25 withheld twin"; sed -e 's/HOUFIN_HERR_SCALE=0.5/HOUFIN_HERR_SCALE=0.25/g' -e 's/SCR_KAJR_HERRC270_F_gpu/SCR_KAJR_HERRC270S25_F_gpu/g' -e 's/SCR_KAJR_HERRC270_HO_/SCR_KAJR_HERRC270S25_HO_/g' $Q/04_SCR_KAJR_HERRC270_HO_gpu.task; } > $ST/04_SCR_KAJR_HERRC270S25_HO_gpu.task
# SPL0
{ echo "$H HERRC270SPL0 = HERRC270 with readout.split false (ov jr_finspl0); F start = HERRC270 F final; HO from own F final"; sed -e 's/jr_fin\.json/jr_finspl0.json/g' -e "s|INIT=\"$B/inits/init_herrc270z.npz\"|INIT=\"$FIN\"|" -e 's/SCR_KAJR_HERRC270_F_/SCR_KAJR_HERRC270SPL0_F_/g' $Q/04_SCR_KAJR_HERRC270_F_gpu.task; } > $ST/04_SCR_KAJR_HERRC270SPL0_F_gpu.task
{ echo "$H HERRC270SPL0 withheld twin"; sed -e 's/jr_fin\.json/jr_finspl0.json/g' -e 's/SCR_KAJR_HERRC270_F_gpu/SCR_KAJR_HERRC270SPL0_F_gpu/g' -e 's/SCR_KAJR_HERRC270_HO_/SCR_KAJR_HERRC270SPL0_HO_/g' $Q/04_SCR_KAJR_HERRC270_HO_gpu.task; } > $ST/04_SCR_KAJR_HERRC270SPL0_HO_gpu.task
for f in $ST/04_SCR_KAJR_HERRC270{S25,SPL0}_{F,HO}_gpu.task; do echo "== $(basename $f)"; grep -o "HERR_SCALE=[0-9.]*\|jr_fin[a-z0-9]*\.json\|INIT=\"[^\"]*\"\|SCR_KAJR_[A-Z0-9_]*gpu" $f | sort | uniq -c; done
