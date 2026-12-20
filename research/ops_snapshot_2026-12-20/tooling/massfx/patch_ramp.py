"""patch_ramp 12-10 (user via the paper session; register B17): HOUFIN_DISEASE_RAMP_YRS overrides the compact onset-gate duration
(default: the overlay's duration_years, 3). Unset or 3 -> byte-identical. Test arm: 1."""
import sys
p = sys.argv[1]; s = open(p).read()
a = ("        duration = float(spec[\"duration_years\"])\n")
b = ("        duration = float(spec[\"duration_years\"])\n"
     "        _ry = os.environ.get(\"HOUFIN_DISEASE_RAMP_YRS\")   # patch_ramp 12-10: test the epizootic onset ramp length (default: overlay)\n"
     "        if _ry not in (None, \"\"):\n"
     "            duration = float(_ry)\n")
assert s.count(a) == 1; s = s.replace(a, b)
a = "import math\n"
assert s.count(a) == 1; s = s.replace(a, "import math\nimport os\n", 1)
open(p, 'w').write(s); print('patched')
