r"""mk_pws10.py (12-08): build laplace_fit_smc_pws10.py from pws9. Worker-loss handling only; target, moves and RNG unchanged.
1. Pool.shares(): before splitting a move batch, poll every live worker process and drop the dead ones, so a worker that died
   between requests gets no share (pws9 assigned it a share and then rank 0 recomputed it serially).
2. Pool.map(): the shares of ranks lost DURING a request are split across rank 0 AND the live workers and run in parallel
   (pws9: rank 0 recomputed them one rank after another while the live workers idled). Particle results depend only on the
   per-particle keys, so the assignment does not change any result (as for pws8 balancing). SMC_REDIST=0 restores pws9 exactly.
"""
import sys, pathlib
src = pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'); dst = pathlib.Path(sys.argv[2])

def sub(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, (n, old[:80])
    src = src.replace(old, new)

# 1. shares(): drop dead workers first
sub("""        live = [0] + sorted(self.conns)
        if os.environ.get('SMC_BALANCE', '1') != '1'""",
"""        for r in list(self.conns):                                                    # pws10: drop workers that died between requests
            try:
                self._check_alive(only=r)
            except WorkerLost as e:
                self._drop(r, f'before sharing: {e.why}')
        live = [0] + sorted(self.conns)
        if os.environ.get('SMC_BALANCE', '1') != '1'""")

# 2. map(): parallel redistribution of lost shares
sub("""    def map(self, kind, per_rank, local_fn, local_any=None):""",
"""    def map(self, kind, per_rank, local_fn, local_any=None, local_pay=None):""")
sub("""        for r in range(1, self.W):
            if r not in res:
                if local_any is None:
                    self.fail(f'rank {r} lost and no local fallback for {kind}')
                res[r] = local_any(r)
        return res""",
"""        missing = [r for r in range(1, self.W) if r not in res]
        if missing and local_pay is not None and os.environ.get('SMC_REDIST', '1') == '1':
            res.update(self._redistribute(kind, [per_rank[r] for r in missing], missing, local_pay))
            return res
        for r in missing:
            if local_any is None:
                self.fail(f'rank {r} lost and no local fallback for {kind}')
            res[r] = local_any(r)
        return res

    @staticmethod
    def _items(pay):
        return (pay[0], list(pay[1])) if (isinstance(pay, tuple) and len(pay) == 2 and isinstance(pay[0], dict)) else (None, list(pay))

    def _redistribute(self, kind, pays, missing, local_pay):
        \"\"\"pws10: run the lost ranks' payloads on rank 0 + live workers in parallel; repeat with what is lost again.\"\"\"
        ctx = None; items = []
        for p in pays:
            c, its = self._items(p); ctx = c if c is not None else ctx; items += its
        wrap = (lambda its: (ctx, its)) if ctx is not None else (lambda its: its)
        out = []; rnd = 0
        while items:
            live = sorted(self.conns); k = 1 + len(live); chunks = [items[j::k] for j in range(k)]
            self.log and self.log(dict(stage='smc_redistribute', kind=kind, lost_ranks=missing, n_items=len(items), live_ranks=live, round=rnd))
            sent, left = [], []
            for r, ch in zip(live, chunks[1:]):
                if not ch:
                    continue
                try:
                    self.conns[r].send((kind, wrap(ch))); sent.append((r, ch))
                except (OSError, ConnectionError) as e:
                    self._drop(r, f'redistribute send: {type(e).__name__}'); left += ch
            if chunks[0]:
                out += list(local_pay(wrap(chunks[0])))
            for r, ch in sent:
                try:
                    out += list(self._recv(r)[1])
                except WorkerLost as e:
                    self._drop(r, f'redistribute {kind}: {e.why}'); left += ch
            items = left; rnd += 1
        res = {r: [] for r in missing}; res[missing[0]] = out
        return res""")

# dist(): give map a payload-level local evaluator
sub("""                           local_any=lambda r: local_fn(per[r]))""",
"""                           local_any=lambda r: local_fn(per[r]), local_pay=lambda p: local_fn(p[1] if ctx is not None else p))""")

src = src.replace('laplace_fit_smc_pws9', 'laplace_fit_smc_pws10')
dst.write_text(src, encoding='utf-8', newline='\n'); print('wrote', dst)
