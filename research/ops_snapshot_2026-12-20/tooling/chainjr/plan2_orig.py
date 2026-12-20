"""plan2.py RUNDIR MAXIT INIT -> 'RUN init maxiter segdir done' | 'DONE best segdir 0 done' (resume across segments, as levers/plan.py)."""
import sys, json, glob, os
R, MAX, INIT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
segs = sorted([p for p in glob.glob(f'{R}/seg[0-9]*') if os.path.isdir(p)], key=lambda p: int(p.rsplit('seg', 1)[1]))
tot = 0
for s in segs:
    it = 0
    if os.path.exists(f'{s}/result.json'):
        it = json.load(open(f'{s}/result.json'))['iterations']
    elif os.path.exists(f'{s}/trace.jsonl'):
        for l in open(f'{s}/trace.jsonl'):
            try: it = max(it, int(json.loads(l).get('iteration', 0)))
            except Exception: pass
    tot += it
last = segs[-1] if segs else None
if last and os.path.exists(f'{last}/result.json'):
    r = json.load(open(f'{last}/result.json'))
    stalled = 0
    for s in segs:
        if os.path.exists(f'{s}/result.json'):
            q = json.load(open(f'{s}/result.json'))
            if q.get('gradient_l2', 0) > 1000 and 'TOTAL NO. OF ITERATIONS' not in q['message']: stalled += 1
    # a stop with a large gradient is an L-BFGS stall, not convergence: restart from best_params (fresh memory), up to 4 times
    if tot >= MAX or ('TOTAL NO. OF ITERATIONS' not in r['message'] and (r.get('gradient_l2', 0) <= 1000 or stalled >= 4)):
        print('DONE', f'{last}/best_params.npz', 0, last, tot); sys.exit()
init = INIT
for s in reversed(segs):
    if os.path.exists(f'{s}/best_params.npz'): init = f'{s}/best_params.npz'; break
print('RUN', init, max(MAX - tot, 1), f'{R}/seg{len(segs) + 1}', tot)
