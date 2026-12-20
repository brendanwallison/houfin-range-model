import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
a = "Mechanism likely truncated temporal context at the series end; untested (ledger 682)"
assert s.count(a) == 1
b = ("Mechanism ESTABLISHED 12-08 (ledger 685): not the encoder (DESK input and output EMAs are causal; raw DESK change in 2025 is below normal), "
     "but the summer regional field R of the calibration (z_assim field_d / zjoint): its cubic B-spline time basis (knot spacing 10 from 1902) leaves a "
     "3-year last interval (knots 2022, 2025 clamped), so one coefficient acts only on 2023-25 (basis .04/.30/1.00). Refit of seed 1 without the 2022 knot, "
     "same objective and loss (.001916): yearly change 2024/2025 .0069/.0078 vs shipped .0084/.0133 (1966-2015 median .0082); winter block (no R) never jumped. "
     "Fix for a production rebuild: knots anchored at the series end (no short last interval), then Stage F and refit")
s = s.replace(a, b); open(p, 'w', encoding='utf-8').write(s); print('ok')
