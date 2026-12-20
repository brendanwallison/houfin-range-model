import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def R(a, b):
    global s
    assert s.count(a) == 1, a[:70]; s = s.replace(a, b)
fmt = "('%+.1f' % np.median(dif)).replace('.0', '')"
R("f'median difference {np.median(dif):+.0f} yr'", "'median difference ' + " + fmt + " + ' yr'")
R("Region-years with fewer than 10 routes are omitted. ",
  "Region-years with fewer than 10 routes are omitted; the survey did not run in 2020 (the gap). ")
R('''"**b**, Year the model's House Finch population establishes in each eastern state or province (mated fraction sustained above one half) against the documented first breeding year; "
            f"dashed, 1:1. Median difference {np.median(dif):+.0f} years, mean absolute difference {np.mean(np.abs(dif)):.1f} years; {within5:.0%} within 5 years. "''',
  '''"**b**, One point per eastern state or province: the year the model's House Finch population establishes there (mated fraction at least one half for five consecutive years in at least one "
            "of the state's survey-route cells) against the documented first breeding year; dashed, 1:1. Median difference " + ('%+.1f' % np.median(dif)) + f" years (model later), mean absolute difference "
            f"{np.mean(np.abs(dif)):.1f} years; {within5:.0%} within 5 years. The outlier is Maryland (documented first breeding 1963, model 1972). "''')
R('''(region-years with fewer than 10 routes omitted), grouped by Level I region''', '''(region-years with fewer than 10 routes omitted; no survey in 2020), grouped by Level I region''')
R('''"Number in the corner: share of plotted years whose observed mean lies inside the 5–95% predictive band. The band carries route and count noise only (best fit, no parameter "
            "uncertainty, no shared year-to-year shocks), so coverage below 90% is expected. Best fit; provisional (no posterior intervals)." + chr(10)''',
  '''"Number in the corner: share of plotted years whose observed mean lies inside the 5–95% predictive band. Coverage is median " + f"{np.median(covs):.0%}, range {min(covs):.0%}–{max(covs):.0%}" + " against a nominal 90%: "
            "low because the bands carry route effects and count noise only, without parameter uncertainty (best fit) or shocks shared by all routes in a year. Best fit; provisional (no posterior intervals)." + chr(10)''')
R("    covs = [summ[k]['coverage90'] for k in ED2L]\n", "    covs = [summ[k]['coverage90'] for k in ED2L]\n    print('routes in 2020 (all L2):', int(c2[:, 2020 - 1966].sum()), flush=True)\n")
open(p, 'w', encoding='utf-8').write(s); print('ok')
