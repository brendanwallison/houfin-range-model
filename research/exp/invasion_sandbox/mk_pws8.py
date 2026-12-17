# laplace_fit_smc_pws8.py = pws7 + cross-node workers with graceful fallback (user 11-27: one full posterior sooner; "sufficient guardrails
# that you are confident it will not lose us work").
#  - SMC_REMOTE_WORKERS="node:gpu[,node:gpu]": worker ranks are launched on those nodes over ssh (shared filesystem); the listener binds
#    0.0.0.0 and advertises this host's name. Entries naming this host are dropped (no double-booking of our own GPU).
#  - FALLBACK: a worker that fails to connect (SMC_WORKER_START_TIMEOUT), exits, disconnects, errors or exceeds SMC_WORKER_TIMEOUT is
#    marked dead and its share of particles is computed by rank 0 (identical results: per-particle RNG keys). The run never aborts on a
#    worker failure; it continues on fewer GPUs. Every fallback is logged (stage 'smc_worker_fallback').
#  - ssh keepalives (ServerAliveInterval 30, CountMax 4) so a vanished node is detected in ~2 min.
# Without SMC_REMOTE_WORKERS and with no failures = pws7 exactly.  Usage: python mk_pws8.py SRC_PWS7 DST_PWS8
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()

def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (s.count(old), old[:80])
    s = s.replace(old, new)

# --- Pool.__init__: remote launch + bind address
rep("""        from multiprocessing.connection import Listener
        self.key = secrets.token_bytes(16)
        self.listener = Listener(('127.0.0.1', 0), authkey=self.key)
        host, port = self.listener.address
        base = json.loads(os.environ['SMC_WORKER_CMD']) if os.environ.get('SMC_WORKER_CMD') else None
        for r in range(1, W):
            env = dict(os.environ, SMC_WORKER_RANK=str(r), SMC_WORKER_ADDR=f'{host}:{port}', SMC_WORKER_AUTH=self.key.hex())
            if gpus:
                env['CUDA_VISIBLE_DEVICES'] = gpus[r - 1]
            cmd = base if base else [sys.executable, os.path.abspath(__file__)] + _worker_argv(_ARGV, r)
            fh = open(out / f'worker_{r}.log', 'a')
            self.procs[r] = subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=os.getcwd())
        self._pending = {}
""", """        from multiprocessing.connection import Listener
        import socket, shlex
        self.key = secrets.token_bytes(16); self.dead = set(); self.log = None
        self.remote = _remote_workers()                                               # pws8: {rank: (node, gpu)}
        self.listener = Listener((('0.0.0.0' if self.remote else '127.0.0.1'), 0), authkey=self.key)
        port = self.listener.address[1]
        host = socket.gethostname() if self.remote else '127.0.0.1'
        base = json.loads(os.environ['SMC_WORKER_CMD']) if os.environ.get('SMC_WORKER_CMD') else None
        for r in range(1, W):
            env = dict(os.environ, SMC_WORKER_RANK=str(r), SMC_WORKER_ADDR=f'{host}:{port}', SMC_WORKER_AUTH=self.key.hex())
            if gpus and r not in self.remote:
                env['CUDA_VISIBLE_DEVICES'] = gpus[r - 1]
            cmd = base if base else [sys.executable, os.path.abspath(__file__)] + _worker_argv(_ARGV, r)
            if r in self.remote:                                                      # pws8: ssh launch on the remote node
                node, gpu = self.remote[r]
                keep = {k: v for k, v in env.items() if k.startswith(('SMC_', 'HMC_', 'HOUFIN_', 'XLA_', 'JAX_', 'TAKEOVER_', 'AGE_MODEL', 'SBX_'))
                        or k in ('CODE', 'PYTHONPATH', 'PATH', 'LD_LIBRARY_PATH', 'HOME', 'USER', 'TMPDIR')}
                keep['CUDA_VISIBLE_DEVICES'] = str(gpu)
                inner = 'cd ' + shlex.quote(os.getcwd()) + ' && exec env ' + ' '.join(f'{k}={shlex.quote(str(v))}' for k, v in keep.items()) \\
                        + ' ' + ' '.join(shlex.quote(c) for c in cmd)
                cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=4', '-o', 'ConnectTimeout=30', node, inner]
                env = dict(os.environ)
            fh = open(out / f'worker_{r}.log', 'a')
            self.procs[r] = subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=os.getcwd())
        self._pending = {}
""")

# --- failures become per-rank WorkerLost (caught by map/setup) instead of aborting the run
rep("""    def _check_alive(self):
        for r, p in self.procs.items():
            rc = p.poll()
            if rc is not None:
                self.fail(f'worker {r} exited with rc {rc} (see {self.out}/worker_{r}.log)')
""", """    def _check_alive(self, only=None):
        for r, p in self.procs.items():
            if r in self.dead or (only is not None and r != only):
                continue
            rc = p.poll()
            if rc is not None:
                raise WorkerLost(r, f'worker {r} exited with rc {rc} (see {self.out}/worker_{r}.log)')

    def _drop(self, r, why):                                                          # pws8
        self.dead.add(r); c = self.conns.pop(r, None)
        try:
            c is not None and c.close()
        except Exception:
            pass
        p = self.procs.get(r)
        try:
            p is not None and p.poll() is None and p.kill()
        except Exception:
            pass
        msg = dict(stage='smc_worker_fallback', rank=r, reason=why[:400], live_ranks=sorted(self.conns), t=time.strftime('%m-%d %H:%M:%S'))
        print(json.dumps(msg), flush=True)
        if self.log is not None:
            try:
                self.log(msg)
            except Exception:
                pass
""")

# setup: workers that never connect / fail the U check are dropped, not fatal
rep("""    def setup(self, payload, U0, log):
        t0 = time.time()
        while len(self._pending) < self.W - 1:
            self._check_alive()
            if time.time() - t0 > self.t_start:
                self.fail(f'only {len(self._pending)} of {self.W - 1} workers connected within {self.t_start:.0f} s')
            time.sleep(1.0)
        self.conns = dict(self._pending)
        for r, c in self.conns.items():
            c.send(('setup', payload))
        rep = {r: self._recv(r) for r in self.conns}
        tol = float(os.environ.get('SMC_WORKER_TOL', 1e-6))
        diffs = {r: float(v[2] - U0) for r, v in rep.items()}
        log(dict(stage='smc_workers', W=self.W, ranks=sorted(self.conns), load_wait_sec=round(time.time() - t0),
                 U_ref_diff=diffs, gpus=os.environ.get('SMC_WORKER_GPUS', '')))
        bad = {r: d for r, d in diffs.items() if not abs(d) <= tol}
        if bad:
            self.fail(f'workers evaluate a different U at the reference point: {bad} (tol {tol})')
""", """    def setup(self, payload, U0, log):
        self.log = log; t0 = time.time()
        while len(self._pending) + len(self.dead) < self.W - 1:
            for r in range(1, self.W):
                if r in self._pending or r in self.dead:
                    continue
                try:
                    self._check_alive(only=r)
                except WorkerLost as e:
                    self._drop(r, f'before connecting: {e.why}')
            if time.time() - t0 > self.t_start:
                for r in range(1, self.W):
                    if r not in self._pending and r not in self.dead:
                        self._drop(r, f'did not connect within {self.t_start:.0f} s')
                break
            time.sleep(1.0)
        self.conns = {r: c for r, c in self._pending.items() if r not in self.dead}
        diffs = {}
        for r in list(self.conns):
            try:
                self.conns[r].send(('setup', payload)); diffs[r] = float(self._recv(r)[2] - U0)
            except WorkerLost as e:
                self._drop(r, f'setup: {e.why}')
            except (OSError, ConnectionError) as e:
                self._drop(r, f'setup send: {type(e).__name__}')
        tol = float(os.environ.get('SMC_WORKER_TOL', 1e-6))
        for r, d in list(diffs.items()):
            if not abs(d) <= tol:
                self._drop(r, f'different U at the reference point: {d} (tol {tol})')
        log(dict(stage='smc_workers', W=self.W, ranks=sorted(self.conns), dead=sorted(self.dead), load_wait_sec=round(time.time() - t0),
                 U_ref_diff=diffs, gpus=os.environ.get('SMC_WORKER_GPUS', ''), remote={str(k): v for k, v in self.remote.items()}))
""")

rep("""    def _recv(self, r):
        c = self.conns[r]; t0 = time.time()
        while True:
            try:
                if c.poll(5.0):
                    msg = c.recv(); break
            except (EOFError, OSError, ConnectionError) as e:
                self.fail(f'lost connection to worker {r}: {type(e).__name__}')
            self._check_alive()
            if time.time() - t0 > self.t_batch:
                self.fail(f'worker {r} did not answer within {self.t_batch:.0f} s')
        if msg[0] == 'error':
            self.fail(f'worker {r} raised:\\n{msg[2]}')
        return msg
""", """    def _recv(self, r):
        c = self.conns[r]; t0 = time.time()
        while True:
            try:
                if c.poll(5.0):
                    msg = c.recv(); break
            except (EOFError, OSError, ConnectionError) as e:
                raise WorkerLost(r, f'lost connection: {type(e).__name__}')
            self._check_alive(only=r)
            if time.time() - t0 > self.t_batch:
                raise WorkerLost(r, f'no answer within {self.t_batch:.0f} s')
        if msg[0] == 'error':
            raise WorkerLost(r, f'worker raised: {msg[2][-300:]}')
        return msg
""")

rep("""    def map(self, kind, per_rank, local_fn):
        \"\"\"per_rank: {rank: payload}. Sends remote payloads, computes rank 0 locally, gathers. Returns {rank: result}.\"\"\"
        for r, c in self.conns.items():
            try:
                c.send((kind, per_rank[r]))
            except (OSError, ConnectionError) as e:
                self.fail(f'cannot send to worker {r}: {type(e).__name__}')
        res = {0: local_fn(per_rank[0])}
        for r in self.conns:
            res[r] = self._recv(r)[1]
        return res
""", """    def map(self, kind, per_rank, local_fn, local_any=None):
        \"\"\"per_rank: {rank: payload}. Sends remote payloads, computes rank 0 locally, gathers. Returns {rank: result}.
        pws8: local_any(r) computes rank r's share on rank 0; used for dead ranks and for any rank that fails mid-request.\"\"\"
        sent = []
        for r, c in list(self.conns.items()):
            try:
                c.send((kind, per_rank[r])); sent.append(r)
            except (OSError, ConnectionError) as e:
                self._drop(r, f'cannot send: {type(e).__name__}')
        res = {0: local_fn(per_rank[0])}
        for r in sent:
            try:
                res[r] = self._recv(r)[1]
            except WorkerLost as e:
                self._drop(r, f'{kind}: {e.why}')
        for r in range(1, self.W):
            if r not in res:
                if local_any is None:
                    self.fail(f'rank {r} lost and no local fallback for {kind}')
                res[r] = local_any(r)
        return res
""")

# exception class + remote parser (before class Pool)
rep("""class Pool:
""", """class WorkerLost(Exception):                                                          # pws8
    def __init__(self, rank, why):
        super().__init__(why); self.rank = rank; self.why = why


def _remote_workers():
    \"\"\"pws8: SMC_REMOTE_WORKERS='node:gpu,...' -> {rank: (node, gpu)} for ranks 1..; entries naming this host are dropped.\"\"\"
    import socket
    me = socket.gethostname().split('.')[0]; out = {}; r = 1
    for t in [t.strip() for t in os.environ.get('SMC_REMOTE_WORKERS', '').split(',') if t.strip()]:
        node, gpu = (t.rsplit(':', 1) + ['0'])[:2]
        if node.split('.')[0] == me:
            continue
        out[r] = (node, gpu); r += 1
    return out


class Pool:
""")

# dist(): give the pool a fallback that can compute ANY rank's share locally
rep("""            res = pool.map(kind, {r: (per[r] if ctx is None else (ctx, per[r])) for r in range(W)}, lambda _p: local_fn(per[0]))
""", """            res = pool.map(kind, {r: (per[r] if ctx is None else (ctx, per[r])) for r in range(W)}, lambda _p: local_fn(per[0]),
                           local_any=lambda r: local_fn(per[r]))
""")

# W follows the remote list when SMC_REMOTE_WORKERS is set (local GPU ids unchanged otherwise)
rep("""    W = int(os.environ.get('SMC_W', 1 + len(_g)))
""", """    W = int(os.environ.get('SMC_W', 1 + len(_g)))
    if os.environ.get('SMC_REMOTE_WORKERS', '').strip():                             # pws8: one rank per (non-self) remote entry
        W = 1 + len(_remote_workers())
""")
open(dst, "w").write(s); print("wrote", dst)
