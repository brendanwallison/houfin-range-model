set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; ST=$B/runs/jr/staged; mkdir -p $ST
H='# 12-18 FINMDW01 (user 12-18): FIN at route SD .1 + native-range map for disease (HOUFIN_DIS_NATW) + native->introduced mixture (end year ~N(1992,2)); tree code_cand7jr5_finm (FIN + mixture, 3-way merge, identity to FIN 3e-11); start = FINSD01 F optimum + MIX intro_mix_end_z'
MX='HOUFIN_DIS_NATW=1 HOUFIN_INTRO_MIX=1 HOUFIN_INTRO_MIX_END=1 HOUFIN_INTRO_MIX_START=1940 HOUFIN_INTRO_MIX_EPS=0.01 HOUFIN_INTRO_MIX_XLOC=1992 HOUFIN_INTRO_MIX_XSD=2'
for s in F HO; do
  { echo "$H"; sed -e "s#code_cand7jr5_fin\"#code_cand7jr5_finm\"#; s#code_cand7jr5_fin/research#code_cand7jr5_finm/research#; s#FINSD01_#FINMDW01_#g; s#HOUFIN_DROP_DEAD=1#HOUFIN_DROP_DEAD=1 $MX#" $Q/tasks_gpu/04_SCR_KAJR_FINSD01_${s}_gpu.task; } > $ST/04_SCR_KAJR_FINMDW01_${s}_gpu.task
done
sed -i "s#^INIT=.*#INIT=\"$B/inits/init_finmdw01_KAJR.npz\"#" $ST/04_SCR_KAJR_FINMDW01_F_gpu.task
grep -E "^(INIT|RUNDIR|PROG)|CODE=" $ST/04_SCR_KAJR_FINMDW01_*_gpu.task | cut -c1-200; grep -o "sigma0 [0-9.]*" $ST/04_SCR_KAJR_FINMDW01_*_gpu.task; grep -c "HOUFIN_DIS_NATW=1 HOUFIN_INTRO_MIX=1" $ST/04_SCR_KAJR_FINMDW01_*_gpu.task
