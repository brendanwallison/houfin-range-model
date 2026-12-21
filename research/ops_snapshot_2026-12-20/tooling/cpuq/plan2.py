"""plan2.py RUNDIR MAXIT INIT -> 'RUN init maxiter segdir done' | 'DONE best segdir 0 done' (resume across segments, as levers/plan.py)."""
import sys, json, glob, os
R, MAX, INIT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
KAJR = '04_SCR_KAJR_' in R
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
    CAP = 8 if KAJR else 4
    # 12-20: knife-edge surfaces -> perturbed hops can land higher; resume from / report the LOWEST-objective segment
    _ob = {s_: json.load(open(f'{s_}/result.json'))['objective'] for s_ in segs if os.path.exists(f'{s_}/result.json') and os.path.exists(f'{s_}/best_params.npz')}
    BEST = min(_ob, key=_ob.get) if (KAJR and _ob) else last
    for s in segs:
        if os.path.exists(f'{s}/result.json'):
            q = json.load(open(f'{s}/result.json'))
            if 'TOTAL NO. OF ITERATIONS' not in q['message'] and (q.get('gradient_l2', 0) > (100 if KAJR else 1000) or (KAJR and q.get('iterations', 99) <= 5 and q.get('gradient_max', 0) > 1.0)): stalled += 1
    # a stop with a large gradient is an L-BFGS stall, not convergence: restart from best_params (fresh memory), up to 4 times
    last_stall = 'TOTAL NO. OF ITERATIONS' not in r['message'] and (r.get('gradient_l2', 0) > (100 if KAJR else 1000) or (KAJR and r.get('iterations', 99) <= 5 and r.get('gradient_max', 0) > 1.0))
    if KAJR:   # 12-16: early-stop stall (<= 5 it, |g|max > 1) -> next segment is a perturbed restart (--perturb .02, seed 10 + stall count; task files read perturb_next)
        if last_stall and stalled < CAP and tot < MAX: open(f'{R}/perturb_next', 'w').write(str(10 + 100 * (sum(map(ord, os.path.basename(R))) % 97) + stalled))
        elif os.path.exists(f'{R}/perturb_next'): os.remove(f'{R}/perturb_next')
    if tot >= MAX or ('TOTAL NO. OF ITERATIONS' not in r['message'] and (not last_stall or stalled >= CAP)):
        print('DONE', f'{BEST}/best_params.npz', 0, BEST, tot); sys.exit()
# 12-21: last segment cut by the time limit (no result.json) -> a perturb_next left from the stall before it is stale; without this the
# next segment restarts perturbed from the timed-out segment's progress
if last and not os.path.exists(f'{last}/result.json') and os.path.exists(f'{last}/best_params.npz') and os.path.exists(f'{R}/perturb_next'): os.remove(f'{R}/perturb_next')
init = INIT
for s in reversed(segs):
    if os.path.exists(f'{s}/best_params.npz'): init = f'{s}/best_params.npz'; break
if KAJR and last and os.path.exists(f'{last}/result.json') and 'BEST' in dir() and os.path.exists(f'{BEST}/best_params.npz'): init = f'{BEST}/best_params.npz'
print('RUN', init, max(MAX - tot, 1), f'{R}/seg{len(segs) + 1}', tot)
