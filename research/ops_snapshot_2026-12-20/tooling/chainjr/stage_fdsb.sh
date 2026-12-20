set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; ST=$B/runs/jr/staged; OVD=$B/refit1202/finch/scr/ov
for o in OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_fin OV_SCR_ddLw_c22_litad100_HO_KA_mv_FP_jr_fin; do
  n=${o/_jr_fin/_jr_findwsb}
  grep -c '"sev_field_budget": 0.5,' $OVD/$o.json
  sed 's/"sev_field_budget": 0.5,/"sev_field_budget": 0.25,/' $OVD/$o.json > $OVD/$n.json
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); s=json.dumps(d); i=s.find('sev_field_budget'); print(s[i:i+25])" $OVD/$n.json
done
H='# 12-18 FINDWSB (user 12-18): FIN + native-range map for disease, regional severity field kept with sev_field_budget .5 -> .25 (stronger prior against it); overlay _jr_findwsb; start = FINDW F optimum'
for s in F HO; do
  { echo "$H"; sed -e "s#FINDW_#FINDWSB_#g; s#_jr_fin.json#_jr_findwsb.json#" $Q/tasks_gpu/04_SCR_KAJR_FINDW_${s}_gpu.task; } > $ST/04_SCR_KAJR_FINDWSB_${s}_gpu.task
done
sed -i "s#^INIT=.*#INIT=\"/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_FINDW_F_gpu/final_best_params.npz\"#" $ST/04_SCR_KAJR_FINDWSB_F_gpu.task
grep -E "^(INIT|RUNDIR|OV)" $ST/04_SCR_KAJR_FINDWSB_*_gpu.task; grep -c "HOUFIN_DIS_NATW=1" $ST/04_SCR_KAJR_FINDWSB_*_gpu.task
