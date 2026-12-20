import sys
p = sys.argv[1]; s = open(p).read()
a = """    def gap(psi):
        Lmob_land = min(Lpop / max(1 - Rbar(psi, Sa), 1e-6), .999)
        m = 1 - Lmob_land * ratio
        return f_site(psi, m, Sa) - f
    try:
        return brentq(gap, 1e-4, .999)
    except ValueError:
        return float('nan') if gap(1e-4) < 0 else 0.0"""
b = """    # feasible psi: mobile realized leaving L_pop / (1 - Rbar) x ratio <= 1
    pmax = brentq(lambda q: Lpop / max(1 - Rbar(q, Sa), 1e-9) * ratio - 1., 1e-6, .999999) if Lpop * ratio < 1 else 0.
    def gap(psi):
        m = 1 - Lpop / (1 - Rbar(psi, Sa)) * ratio
        return f_site(psi, m, Sa) - f
    lo, hi = 1e-6, pmax * (1 - 1e-9)
    g0 = gap(lo)
    if g0 >= 0:
        return 0.0                                  # psi = 0 already gives at least f
    try:
        return brentq(gap, lo, hi)
    except ValueError:
        return float('nan')                         # f not reachable below the feasibility bound"""
assert s.count(a) == 1; s = s.replace(a, b)
s = s.replace("for f in (.946, .93, .92, .90, .88)", "for f in (.98, .97, .96, .946, .93, .92, .90)")
s = s.replace("print('psi solving", "print('f_site at psi = 0:', {L: round(f_site(1e-6, 1 - L * ratio, .5), 3) for L in (.025, .05, .075, .1125)})\nprint('psi solving")
open(p, 'w').write(s); print('ok')
