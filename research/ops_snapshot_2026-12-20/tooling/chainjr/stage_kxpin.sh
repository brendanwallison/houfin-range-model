B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
SRC=$SC/04_SCR_KAJR_FINKX_F_gpu/final_best_params.npz; ls -la $SRC || SRC=$(ls -d $SC/04_SCR_KAJR_FINKX_F_gpu/seg*/best_params.npz | sort -V | tail -1)
echo "src $SRC $(md5sum < $SRC | cut -c1-8)"
/work/07980/bwa386/ls6/houfin/venv/bin/python - $SRC $B/inits/init_kxpin_KAJR.npz <<'PY'
import numpy as np, sys
d = dict(np.load(sys.argv[1])); print('native_leave_juv was', float(d['native_leave_juv'])); d['native_leave_juv'] = np.asarray(0.2129, d['native_leave_juv'].dtype)
np.savez(sys.argv[2], **d); print('saved', sys.argv[2])
PY
for A in F HO; do
  t=$Q/tasks_gpu/04_SCR_KAJR_FINKX_${A}_gpu.task; o=$J/staged/04_SCR_KAJR_FINKXPIN_${A}_gpu.task
  { echo "# 12-18 FINKXPIN (ledger 1096, user-approved test): FINKX with native juvenile leaving HELD at FIN's .2129 (--fix native_leave_juv); start FINKX optimum with that one value reset. Diagnostic of FINKX's gain (price of movement); route SD 1 as FINKX."; cat $t; } \
   | sed -e "s#^EXTRA=\"#EXTRA=\"--fix native_leave_juv #" -e "s#04_SCR_KAJR_FINKX_${A}_gpu#04_SCR_KAJR_FINKXPIN_${A}_gpu#g" > $o
  [ $A = F ] && sed -i "s#^INIT=.*#INIT=\"$B/inits/init_kxpin_KAJR.npz\"#" $o
  grep -E "^EXTRA|^INIT|^RUNDIR" $o | cut -c1-160
done
