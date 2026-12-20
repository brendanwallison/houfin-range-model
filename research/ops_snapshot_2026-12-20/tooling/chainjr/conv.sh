cd /scratch/07980/bwa386/houfin_cpuq/SCR
/work/07980/bwa386/ls6/houfin/venv/bin/python - <<'P'
import json, glob, os
runs = ['04_SCR_KAJR_F_gpu','04_SCR_KAJR_HO_gpu','04_SCR_KAJR_F280_F_gpu','04_SCR_KAJR_F280_HO_gpu','04_SCR_KAJR_AL2_F_gpu','04_SCR_KAJR_AL2_HO_gpu','04_SCR_KAJR_PNJ_F_gpu','04_SCR_KAJR_ALF_F_gpu','04_SCR_KAJR_A2F_F_gpu','04_SCR_KA_FP_F_gpu','04_SCR_KA_FP_HO_gpu','04_SCR_KA_FK_F_gpu','04_SCR_KA_FK_HO_gpu','04_SCR_KA_FPK_F_gpu','04_SCR_KA_FPK_HO_gpu','04_SCR_KA_FE_F_gpu','04_SCR_KA_FE_HO_gpu']
first = True
for r in runs:
    segs = sorted(glob.glob(f'{r}/seg[0-9]*/trace.jsonl'), key=lambda p: int(p.split('/seg')[1].split('/')[0]))
    if not segs: print(r, 'no trace'); continue
    pts = []; t_off = 0; it_off = 0
    for s in segs:
        L = [json.loads(l) for l in open(s) if l.startswith('{"iteration"')]
        if first and L: print('keys', sorted(L[0].keys())[:40]); first = False
        for l in L: pts.append((it_off + l['iteration'], l.get('elapsed', l.get('time', l.get('sec'))), l['objective']))
        if L: it_off = pts[-1][0]
    f0, fN = pts[0][2], pts[-1][2]; n = pts[-1][0]
    def at(d):
        for it, t, f in pts:
            if f - fN <= d: return it
    print(f'{r:28s} segs {len(segs)} iters {n:5d} start-final {f0-fN:9.1f} | iter within 10: {at(10)} 5: {at(5)} 2: {at(2)} 1: {at(1)} 0.5: {at(0.5)} 0.1: {at(0.1)}')
P
