import sys
p, b = sys.argv[1], sys.argv[2]; s = open(p, encoding='utf-8').read(); blk = open(b, encoding='utf-8').read()
anchor = "# ================================================================== ed3a (22): early-CBC presences"
assert s.count(anchor) == 1
for a0, b0 in (("or want('ed2_lean'):\n    import core", "or want('ed2_lean') or want('fig3_lean'):\n    import core"),
               ("or want('ed2_lean'):\n    from src.vis", "or want('ed2_lean') or want('fig3_lean'):\n    from src.vis"),
               ("or want('ed2_lean')):", "or want('ed2_lean') or want('fig3_lean')):")):
    assert s.count(a0) == 1, a0; s = s.replace(a0, b0)
s = s.replace(anchor, blk + anchor)
open(p, 'w', encoding='utf-8').write(s); print('ok')
