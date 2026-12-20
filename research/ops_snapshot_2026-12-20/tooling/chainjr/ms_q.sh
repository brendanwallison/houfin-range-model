SC=/scratch/07980/bwa386/houfin_cpuq/SCR
cat > /tmp/q_$$.py <<'PY'
import numpy as np,sys
for f in sys.argv[1:]:
    print(f)
    d=np.load(f); ks=[k for k in d.files if 'shape' in k or 'lk_mean' in k or 'log_mu' in k]
    print(f.split('/')[-3], {k: np.round(np.asarray(d[k]).ravel()[:3],4).tolist() for k in ks})
PY
module load python3 >/dev/null 2>&1
python3 /tmp/q_$$.py /work/07980/bwa386/ls6/houfin/research/takeover_claude/inits/init_ms85_KAJR_F.npz /work/07980/bwa386/ls6/houfin/research/takeover_claude/inits/init_ms100_KAJR_F.npz </dev/null
