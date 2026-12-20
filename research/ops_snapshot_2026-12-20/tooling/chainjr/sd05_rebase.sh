set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr; ST=$J/staged; OVD=$B/refit1202/finch/scr/ov; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
cp $J/order_extra $J/order_extra.bak_1218d
mkdir -p $J/withdrawn; for a in FINDWNS FINDWSB; do for s in F HO; do mv $Q/tasks_gpu/04_SCR_KAJR_${a}_${s}_gpu.task $J/withdrawn/; done; done
sed -i '/^FINDWNS_F FINDWNS_HO$/d; /^FINDWSB_F FINDWSB_HO$/d' $J/order_extra
H0='# 12-18 route SD .5 is the new standard (user 12-18, withheld unseen-route gain row 1090); base task = FINSD05 (FIN at SD .5); start = FINSD05 F optimum'
FP=$SC/04_SCR_KAJR_FINSD05_F_gpu/final_best_params.npz; ls -la $FP
mk(){ local n=$1 env="$2" ov=$3 h="$4"
  for s in F HO; do
    { echo "$h"; echo "$H0"; sed -e "s#FINSD05_#${n}_#g; s#HOUFIN_DROP_DEAD=1#HOUFIN_DROP_DEAD=1 $env#" $Q/tasks_gpu/04_SCR_KAJR_FINSD05_${s}_gpu.task; } > $ST/04_SCR_KAJR_${n}_${s}_gpu.task
    [ -n "$ov" ] && sed -i "s#_jr_fin.json#_jr_${ov}.json#" $ST/04_SCR_KAJR_${n}_${s}_gpu.task
  done
  sed -i "s#^INIT=.*#INIT=\"$FP\"#" $ST/04_SCR_KAJR_${n}_F_gpu.task; }
mk FINDW05 'HOUFIN_DIS_NATW=1' '' '# 12-18 FINDW05: FIN at SD .5 + native-range map for disease (reference for the two field arms)'
mk FINDWNS05 'HOUFIN_DIS_NATW=1 HOUFIN_NO_WSEV=1' '' '# 12-18 FINDWNS05: FIN at SD .5 + native-range map for disease, no regional severity field'
mk FINDWSB05 'HOUFIN_DIS_NATW=1' 'findwsb' '# 12-18 FINDWSB05: FIN at SD .5 + native-range map for disease, regional severity field budget .5 -> .25'
for f in $ST/04_SCR_KAJR_FINDW{05,NS05,SB05}_*_gpu.task; do echo "$(basename $f): $(grep -o 'sigma0 [0-9.]*' $f) | $(grep -o 'HOUFIN_DROP_DEAD=1 [A-Z_=0-9 ]*' $f | cut -c1-70) | $(grep -o '_jr_[a-z]*.json' $f) | $(grep '^INIT' $f | grep -o '[^/]*/[^/]*$')"; done
cat $J/order_extra | tail -n 3
