import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
anchor = "    @staticmethod\n    def _items(pay):"
add = '''    def map_pull(self, ctx, items, local_items, chunk=2):
        """pws12 (default off, SMC_PULL=1): pull-based MOVE dispatch. items are handed out in chunks of `chunk`; whichever rank
        finishes asks for the next chunk, so no rank waits at the end of a pass for a slower one. Rank 0 computes its chunks in a
        helper thread while this thread serves the workers. Results are unchanged (per-particle RNG keys; move_batch is a per-particle
        loop). A lost worker's in-flight chunk goes back to the queue. Returns (flat results, {rank: n_items})."""
        todo = list(items); out = []; lock = threading.Lock(); done = {0: 0}; err = []
        def take():
            with lock:
                if not todo:
                    return None
                ch = todo[:chunk]; del todo[:chunk]; return ch
        def give_back(ch):
            with lock:
                todo[:0] = ch
        def r0():
            try:
                while True:
                    ch = take()
                    if ch is None:
                        return
                    res = local_items(ch)
                    with lock:
                        out.extend(res); done[0] += len(ch)
            except BaseException as e:
                err.append(e)
        inflight = {}
        for r in list(self.conns):
            ch = take()
            if ch is None:
                break
            try:
                self.conns[r].send(('move', (ctx, ch))); inflight[r] = (ch, time.time()); done.setdefault(r, 0)
            except (OSError, ConnectionError) as e:
                self._drop(r, f'pull send: {type(e).__name__}'); give_back(ch)
        th = threading.Thread(target=r0, daemon=True); th.start()
        while inflight:
            got = False
            for r in list(inflight):
                ch, t0 = inflight[r]; c = self.conns.get(r)
                try:
                    if c is None:
                        raise WorkerLost(r, 'connection gone')
                    try:
                        ready = c.poll(0)
                    except (EOFError, OSError, ConnectionError) as e:
                        raise WorkerLost(r, f'lost connection: {type(e).__name__}')
                    if not ready:
                        self._check_alive(only=r)
                        if time.time() - t0 > self.t_batch:
                            raise WorkerLost(r, f'no answer within {self.t_batch:.0f} s')
                        continue
                    try:
                        msg = c.recv()
                    except (EOFError, OSError, ConnectionError) as e:
                        raise WorkerLost(r, f'lost connection: {type(e).__name__}')
                    if msg[0] == 'error':
                        raise WorkerLost(r, f'worker raised: {msg[2][-300:]}')
                    with lock:
                        out.extend(msg[1]); done[r] = done.get(r, 0) + len(ch)
                    del inflight[r]; got = True
                    if len(msg) > 2:
                        self._note(r, (ctx, ch), float(msg[2]))
                except WorkerLost as e:
                    inflight.pop(r, None); self._drop(r, f'move (pull): {e.why}'); give_back(ch); continue
                nxt = take()
                if nxt is not None:
                    try:
                        c.send(('move', (ctx, nxt))); inflight[r] = (nxt, time.time())
                    except (OSError, ConnectionError) as e:
                        self._drop(r, f'pull send: {type(e).__name__}'); give_back(nxt)
            if not got:
                time.sleep(0.2)
        th.join()
        if err:
            raise err[0]
        if todo:                                                                       # chunks returned after rank 0's thread ended
            rest = list(todo); del todo[:]; out.extend(local_items(rest)); done[0] += len(rest)
        return out, done

'''
assert s.count(anchor) == 1; s = s.replace(anchor, add + anchor)
old = "        cnt = pool.shares(len(items)) if (pool is not None and kind == 'move') else None\n"
new = '''        if pool is not None and kind == 'move' and ctx is not None and os.environ.get('SMC_PULL', '0') == '1':   # pws12 (default off)
            flat, done = pool.map_pull(ctx, sorted(items, key=lambda t: t[0]), local_fn, chunk=max(1, int(os.environ.get('SMC_PULL_CHUNK', '2'))))
            print(json.dumps(dict(stage='smc_balance', mode='pull', counts={str(r): n for r, n in sorted(done.items())})), flush=True)
            return sorted(flat, key=lambda t: t['i'] if isinstance(t, dict) else t[0])
''' + old
assert s.count(old) == 1; s = s.replace(old, new)
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print('ok')
