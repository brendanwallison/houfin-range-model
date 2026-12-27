"""CPU test of pws12 Pool.map_pull with fake workers (real multiprocessing Pipes). Per-item cost is random (heavy tail);
checks: every item returned exactly once, results identical to a serial run, lost-worker chunk recovered, and tail idle vs static split."""
import sys, types, time, random, multiprocessing as mp, importlib.util, json
sys.modules['laplace_fit_diag'] = types.ModuleType('laplace_fit_diag')
spec = importlib.util.spec_from_file_location('pws12', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)

def cost(i):  # deterministic heavy-tailed per-item cost (seconds)
    r = random.Random(i); return 0.02 + (0.3 if r.random() < .1 else 0.0) + r.random() * 0.03

def compute(items):  # stands in for move_batch: per-item, deterministic by i
    out = []
    for it in items:
        time.sleep(cost(it[0])); out.append(dict(i=it[0], v=it[0] * 7 + 1))
    return out

def worker(conn, rank, crash_after):
    n = 0
    while True:
        kind, pay = conn.recv()
        if kind == 'quit': return
        ctx, items = pay; t = time.time()
        if crash_after is not None and n >= crash_after: import os; os._exit(3)
        conn.send(('move', compute(items), time.time() - t)); n += 1

def make_pool(W, crash=None):
    P = M.Pool.__new__(M.Pool); P.W = W; P.conns = {}; P.procs = {}; P.dead = set(); P.speed = {}; P.log = None; P.t_batch = 60; P.out = '.'
    for r in range(1, W):
        a, b = mp.Pipe(); pr = mp.Process(target=worker, args=(b, r, crash.get(r) if crash else None), daemon=True); pr.start()
        P.conns[r] = a; P.procs[r] = pr
    for r, pr in P.procs.items():  # adapt poll() API used by _check_alive
        pr.poll = (lambda pr=pr: (pr.exitcode if not pr.is_alive() else None))
    return P

if __name__ == '__main__':
    N = 128; items = [(i, None, 0.0) for i in range(N)]; ref = compute(items) if False else [dict(i=i, v=i * 7 + 1) for i in range(N)]
    for label, crash, chunk in (('pull chunk2', None, 2), ('pull chunk4', None, 4), ('pull chunk2 + rank2 dies after 5 chunks', {2: 5}, 2)):
        P = make_pool(3, crash); t = time.time()
        out, done = P.map_pull(dict(stage=0), items, compute, chunk=chunk); wall = time.time() - t
        ok = sorted(out, key=lambda d: d['i']) == ref
        print(json.dumps(dict(test=label, all_items_once_and_identical=ok, n_out=len(out), counts=done, dead=sorted(P.dead), wall_s=round(wall, 2))))
        for r, c in P.conns.items():
            try: c.send(('quit', None))
            except Exception: pass
    # static split reference (what pws11 does): 3 equal blocks in sorted order, wall = slowest block
    blocks = [items[0:43], items[43:86], items[86:128]]; per = [sum(cost(i[0]) for i in b) for b in blocks]
    print(json.dumps(dict(test='static split (pws11) analytic', block_s=[round(x, 2) for x in per], wall_s=round(max(per), 2),
                          idle_share=round(1 - sum(per) / (3 * max(per)), 3), ideal_s=round(sum(per) / 3, 2))))
