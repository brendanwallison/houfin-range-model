import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def R(a, b):
    global s
    assert s.count(a) == 1, a[:70]; s = s.replace(a, b)
R("    p.add_argument('--anneal', type=int, default=0)\n",
  "    p.add_argument('--anneal', type=int, default=0)\n"
  "    p.add_argument('--knot_anchor', choices=['start', 'end'], default='start',\n"
  "                   help='time-basis knots counted from the series start (shipped) or back from its end (12-08 fix: no short last interval; register D7)')\n")
R("    d, mp, pt = E.load(a.root)  # production field (mp) + data\n",
  "    d, mp, pt = E.load(a.root)  # production field (mp) + data\n"
  "    if a.knot_anchor == 'end':   # NEW fit only (production mp is already built on its own basis)\n"
  "        _Base = Z.CubicTimeBasis\n"
  "        class _EndAnchored(_Base):\n"
  "            def __init__(self, *a_, **k_):\n"
  "                super().__init__(*a_, **k_)\n"
  "                ks = float(k_.get('knot_spacing', 20)); inner = np.arange(self.end - ks, self.start + ks / 2, -ks)[::-1]\n"
  "                self.knots = np.r_[[self.start] * 4, inner, [self.end] * 4]\n"
  "                self.center = self._raw(np.arange(self.reference[0], self.reference[1] + 1)).mean(0)\n"
  "        Z.CubicTimeBasis = _EndAnchored\n"
  "        print('knot_anchor end: interior knots', _EndAnchored(reference=Z.REF, knot_spacing=pt['cfg']['knot']).knots[4:-4].tolist(), flush=True)\n")
open(p, 'w', encoding='utf-8').write(s); print('ok')
