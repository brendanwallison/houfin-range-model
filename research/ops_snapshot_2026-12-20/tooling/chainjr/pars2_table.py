import json, sys
O = 'E:/Datasets/houfin/grid54/sandbox/FIXATTR/'
ref = sys.argv[1]; tags = sys.argv[2:]
R = json.load(open(O + f'rf_{ref}.json'))['T']
for t in tags:
    d = json.load(open(O + f'rf_{t}.json')); T = d['T']
    print(f'== {t} vs {ref}: f_vg={d.get("f_vg")} gfinite={d.get("gfinite")} n_nonfinite={d.get("n_nonfinite")} gnorm={d.get("gnorm"):.4f} gmax_at={d.get("gmax_at")}')
    for k in T:
        dv = T[k] - R[k]
        if abs(dv) > 1e-9 or k == 'total': print(f'   {k:15s} {T[k]:.6f}  d={dv:+.6f}')
