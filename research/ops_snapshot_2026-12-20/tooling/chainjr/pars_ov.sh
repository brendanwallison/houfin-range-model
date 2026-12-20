set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; OVD=$B/refit1202/finch/scr/ov; PY=/work/07980/bwa386/ls6/houfin/venv/bin/python
cat > $B/runs/jr/mk_pars.py
for v in OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr OV_SCR_ddLw_c22_litad100_HO_KA_mv_FP_jr; do
  for t in spl0 amp5 amp5c; do test ! -e $OVD/${v}_$t.json; done
  $PY $B/runs/jr/mk_pars.py $OVD/$v.json $OVD/$v
done
