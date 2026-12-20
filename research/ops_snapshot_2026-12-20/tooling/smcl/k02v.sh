B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; OVD=$B/refit1202/finch/scr/ov
ls -la $OVD | grep finspl0k02
for f in $OVD/OV_SCR_ddLw_c22_litad100_{KA,HO_KA}_mv_FP_jr_finspl0k02.json; do grep -o '"deviation_sd_fields": \[[^]]*\]' $f; grep -c deviation_sd_fields $f; done
grep -E '^(OV|INIT|RUNDIR)=|HERR_SCALE|HERR=' $J/staged/04_SCR_KAJR_HERRC270SPL0K02_F_gpu.task | cut -c1-250
