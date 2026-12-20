set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; PY=/work/07980/bwa386/ls6/houfin/venv/bin/python
SRC=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F280_F_gpu/seg1/best_params.npz; OUT=$B/inits/init_both_KAJR_F280.npz
test ! -e $OUT
$PY - "$SRC" "$OUT" <<'P'
import sys, numpy as np
p = dict(np.load(sys.argv[1])); assert 'n50_raw' not in p and 'log_inv_total' not in p
p['n50_raw'] = np.asarray(-3.756179450393213); p['log_inv_total'] = np.asarray(-1.9988); np.savez(sys.argv[2], **p); print('init', sys.argv[2], len(p))
P
md5sum $OUT; grep -h '^INIT=\|^OV=\|^RUNDIR=' $B/runs/cpuq/tasks_gpu/04_SCR_KAJR_BOTH_F_gpu.task $B/runs/cpuq/tasks_gpu/04_SCR_KAJR_BOTH_HO_gpu.task
ls -la $B/refit1202/finch/scr/ov/*_jr_both.json
