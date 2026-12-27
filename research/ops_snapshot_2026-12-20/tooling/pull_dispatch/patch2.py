import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
old = "            if not got:\n                time.sleep(0.2)\n        th.join()"
new = """            if not got and inflight:                                                   # wake as soon as any worker answers
                try:
                    from multiprocessing.connection import wait as _wait
                    _wait([self.conns[r] for r in inflight if r in self.conns], timeout=1.0)
                except Exception:
                    time.sleep(0.2)
        th.join()"""
assert s.count(old) == 1; s = s.replace(old, new); open(p, 'w', encoding='utf-8', newline='\n').write(s); print('ok')
