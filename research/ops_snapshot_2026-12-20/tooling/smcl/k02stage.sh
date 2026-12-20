B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; OVD=$B/refit1202/finch/scr/ov; PY=/work/07980/bwa386/ls6/houfin/venv/bin/python
for v in KA HO_KA; do $PY $B/inits/mk_k02.py $OVD/OV_SCR_ddLw_c22_litad100_${v}_mv_FP_jr_finspl0.json $OVD/OV_SCR_ddLw_c22_litad100_${v}_mv_FP_jr_finspl0k02.json </dev/null; done
for v in F HO; do
  s=$J/staged/04_SCR_KAJR_HERRC270SPL0_${v}_gpu.task; d=$J/staged/04_SCR_KAJR_HERRC270SPL0K02_${v}_gpu.task
  grep -v '^#' $s | sed -e 's/HERRC270SPL0/HERRC270SPL0K02/g' -e 's/jr_finspl0\.json/jr_finspl0k02.json/' > $d
  [ $v = F ] && sed -i "s#^INIT=.*#INIT=\"/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270SPL0_F_gpu/final_best_params.npz\"#" $d
  sed -i "1i # 12-20 HERRC270SPL0K02 = split readout off + capacity private-term deviation sd 1.0 -> .2 (ov jr_finspl0k02; ledger 1165); F start = HERRC270SPL0 F final; HO from own F final" $d
  echo "== $v"; diff $s $d | cut -c1-220
done
