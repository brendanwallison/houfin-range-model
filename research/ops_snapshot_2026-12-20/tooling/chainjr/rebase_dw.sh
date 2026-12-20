B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
mv /tmp/init_npdw05_KAJR.npz /tmp/init_fdepdw05_KAJR.npz /tmp/init_herrdw05_KAJR.npz $B/inits/ && md5sum $B/inits/init_{npdw05,fdepdw05,herrdw05}_KAJR.npz | cut -c1-8 | tr '\n' ' '; echo
ls $J/locks; ls -d $SC/04_SCR_KAJR_{FINNP05,FINON205,FINCAP05,FDEP05,HERR05}_* 2>/dev/null
DWF=$SC/04_SCR_KAJR_FINDW05_F_gpu/final_best_params.npz; md5sum $DWF | cut -c1-8
for arm in FINNP05 FINON205 FINCAP05 FDEP05 HERR05; do
 case $arm in FINNP05) I=$B/inits/init_npdw05_KAJR.npz;; FDEP05) I=$B/inits/init_fdepdw05_KAJR.npz;; HERR05) I=$B/inits/init_herrdw05_KAJR.npz;; *) I=$DWF;; esac
 for A in F HO; do f=$Q/tasks_gpu/04_SCR_KAJR_${arm}_${A}_gpu.task; cp $f $J/staged/$(basename $f).pre_dw
  sed -i -e "1s#^#\# 12-18 REBASED onto FINDW05 (user 12-18: presumptive leader; variants follow the leader): + HOUFIN_DIS_NATW=1, start from FINDW05-based init (ledger 1106)\n#" -e "/^export CODE=/ s#\$# HOUFIN_DIS_NATW=1#" $f
  [ $A = F ] && sed -i "s#^INIT=.*#INIT=\"$I\"#" $f
  cp $f $J/staged/
  echo "$arm $A: $(grep -c 'HOUFIN_DIS_NATW=1' $f) $(grep '^INIT' $f | sed 's#.*/##')"; done; done
