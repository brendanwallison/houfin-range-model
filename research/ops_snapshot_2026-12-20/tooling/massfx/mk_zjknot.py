import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding='utf-8').read()
a = "    d, mp, pt = E.load(a.root)  # production field (mp) + data\n"
assert s.count(a) == 1
patch = a + '''    import os as _os
    if _os.environ.get('ZJ_DROP_KNOT'):   # end-effect test (12-08): drop one interior time knot for the NEW fit only (production mp already loaded)
        _drop = float(_os.environ['ZJ_DROP_KNOT']); _Base = Z.CubicTimeBasis
        class _Patched(_Base):
            def __init__(self, *a_, **k_):
                super().__init__(*a_, **k_)
                self.knots = self.knots[self.knots != _drop]
                self.center = self._raw(np.arange(self.reference[0], self.reference[1] + 1)).mean(0)
        Z.CubicTimeBasis = _Patched
        print('ZJ_DROP_KNOT', _drop, flush=True)
'''
s = s.replace(a, patch)
open(dst, 'w', encoding='utf-8').write(s); print('ok')
