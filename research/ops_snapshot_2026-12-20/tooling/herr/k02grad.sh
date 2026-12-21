#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
P=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_HERRC270SPL0K02_F_gpu/seg2.npz
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_BASIS=$X/herr_basis_c270.npz"
export RF_SIGMA=0.5 NREP=1; C="IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms $FINE IMX_CODE=code_cand7jr5_finherr"
bash $D/intromix_run2.sh t_K02GRAD 13-20 8 $C IMX_INIT=$P HOUFIN_HERR_SCALE=0.5 IMX_OV=OV_KA_mv_FP_newprior_finspl0k02_local.json
/home/breallis/houfin/venv/bin/python - <<'PY'
import json, numpy as np, collections
X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
g=np.load(X+'grad_t_K02GRAD.npy'); L=json.load(open(X+'labs_t_K02GRAD.json')); r=json.load(open(X+'rf_t_K02GRAD.json'))
print('total', r['T']['total'], 'gnorm', r.get('gnorm'), 'gmax', r.get('gmax'), r.get('gmax_at'))
S=collections.defaultdict(list)
for l,v in zip(L,g): S[l.split('[')[0].split('.')[0]].append(v)
rows=sorted(((k, float(np.sqrt(np.sum(np.square(v)))), float(np.max(np.abs(v))), len(v)) for k,v in S.items()), key=lambda t:-t[1])
for k,n,m,c in rows[:15]: print(f"{k:32s} l2 {n:9.2f} max {m:8.2f} n {c}")
i=np.argsort(-np.abs(g))[:12]; print([ (L[j], round(float(g[j]),2)) for j in i])
PY
