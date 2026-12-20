"""patch_nestA.py (12-09, user via editor; register B10): the nest likelihood's expected fledglings per nest must not include the mated
fraction A(B) -- mate shortage lowers the NUMBER of nests, not fledglings per nest. Switch HOUFIN_NEST_NOALLEE=1 (default off = current
model exactly): the reproduction step's realized-fecundity readout (return_F path, used only by the nest likelihood via nest_cells) returns
the crowding-only fecundity F_eff instead of F_eff * A(B) * pairing factor. Population dynamics unchanged either way.
usage: python patch_nestA.py <code_root>"""
import sys
from pathlib import Path
p = Path(sys.argv[1]) / 'src/model/age_forward.py'; s = p.read_text()
if 'NEST_NOALLEE' in s:
    print('already patched'); sys.exit(0)
a = "PSI_ANNUAL = os.environ.get('HOUFIN_PSI_ANNUAL', '0') == '1'"
assert s.count(a) == 1
s = s.replace(a, "NEST_NOALLEE = os.environ.get('HOUFIN_NEST_NOALLEE', '0') == '1'   # patch_nestA (12-09): nest readout without the mated fraction\n" + a)
b = "    if return_F:\n        return N_a_new, N_j_new, F_actual\n"
assert s.count(b) == 1, s.count(b)
s = s.replace(b, "    if return_F:\n        return N_a_new, N_j_new, (F_eff if NEST_NOALLEE else F_actual)   # patch_nestA: nests exist only where pairs formed\n")
p.write_text(s); print('patched', p)
