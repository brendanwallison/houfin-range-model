R=/scratch/07980/bwa386/houfin_cpuq/SCR
for t in 04_SCR_KAJR_HERRC270_HO_gpu 04_SCR_KAJR_FINDW05_HO_gpu 04_SCR_KAJR_HERRS50REL_HO_gpu; do echo "== $t"; ls -d $R/$t/seg* | grep -v log | sort -V | tr '\n' ' '; echo; L=$(ls $R/$t/seg*log* $R/$t/*.log 2>/dev/null | sort -V | tail -1); grep -aE "^ *(it|iter)|loss|STOP|converg|cap" $L 2>/dev/null | tail -3; done
