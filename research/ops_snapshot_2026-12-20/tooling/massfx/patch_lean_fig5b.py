import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
old = "F.save(fig, 'fig4_sources_sinks', cap, a, rec)"
new = """_c0 = cap.index('**c**,'); _d0 = cap.index('**d**,')
capC = '**Extended Data Fig. 6a (panel) | Regional contribution by era.** Breeder-weighted median' + cap[_c0 + len('**c**, Breeder-weighted median'):_d0].rstrip() + ' Best fit; provisional (no posterior intervals).' + chr(10)
cap = cap[:_c0] + '**c**,' + cap[_d0 + 6:]
cap = cap.replace('Rows are CEC Level I regions and the Level II ecoregions holding at least 2% of continental breeders (share in parentheses).', 'Rows are CEC Level I regions and all occupied cells (share of continental breeders in parentheses).').replace('Occupied for d:', 'Occupied for c:')
F.save(figC, 'ed6_panel_regional_median_C', capC, a, None)
F.save(fig, 'fig4_sources_sinks', cap, a, rec)"""
assert s.count(old) == 1; s = s.replace(old, new)
open(p, 'w', encoding='utf-8').write(s); print('patched')
