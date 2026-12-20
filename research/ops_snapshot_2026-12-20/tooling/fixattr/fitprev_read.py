"""12-16 preview readout: final terms vs corrected (rf_unpin_terms.json 'T'), prior read from the prior term; readouts first vs last."""
import json, numpy as np
O = '/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR'
C = json.load(open(f'{O}/rf_unpin_terms.json'))['T']
for a in ['mix', 'nshape', 'both']:
    L = [json.loads(l) for l in open(f'{O}/fit_fitprev_{a}/trace.jsonl')]
    t = [l for l in L if 'terms' in l]; f, z = t[0], t[-1]
    print(f'\n== {a}: last-terms iter {z["iteration"]}, total {z["total"]:.2f} (corr {C["total"]:.2f}, d {z["total"]-C["total"]:+.2f}); grad_max {L[-1]["grad_max"]:.1f}; last iter {L[-1]["iteration"]} total {L[-1]["total"]:.2f}')
    print('  term: final-corr | final-first(iter %d)' % f['iteration'])
    for k in sorted(z['terms']):
        v = z['terms'].get(k, z.get(k))
        if v is None or k == 'total': continue
        fv = f['terms'].get(k, f.get(k)); cv = C.get(k)
        print(f'  {k:16s} {"" if cv is None else f"{v-cv:+9.2f}"} | {v-fv:+8.2f}')
    print('  data (sum of non-prior terms) - corr: %+.2f' % (sum(v for k, v in z['terms'].items() if k not in ('prior', 'total', 'residual')) - sum(v for k, v in C.items() if k not in ('prior', 'total', 'residual'))))
    r0 = next(l['read'] for l in L if 'read' in l); r1 = [l['read'] for l in L if 'read' in l][-1]
    for k in r1: print(f'  read {k:22s} {r0[k]:.4f} -> {r1[k]:.4f}')
