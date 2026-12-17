# laplace_fit_smc_pws7.py = pws6 + SMC_FIX_TAIL (user 11-27: "drop them"): named tail coordinates that no likelihood term reads are held
# at their init values and removed from the sampled vector. The sampler moves the reduced vector; parts() sees the full vector with the
# fixed slots filled. HMC_TAIL_PRIOR entries on fixed slots are dropped (constants); entries on kept slots are re-indexed.
# Default (SMC_FIX_TAIL unset) = pws6 exactly.  Usage: python mk_pws7.py SRC_PWS6 DST_PWS7
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()

# 1. labels follow the reduction
a = "    return labs, len(labs) == n\n"
assert s.count(a) == 1
s = s.replace(a, "    if hasattr(parts, '_keep'):   # pws7: labels of the kept coordinates only\n"
                 "        labs = [labs[i] for i in parts._keep] if len(labs) == parts._nfull else labs\n" + a)

# 2. reduction helper (after element_labels)
b = "def worker_entry(a, parts, coords, x0, jax, jnp, *rest):\n"
assert s.count(b) == 1
helper = '''def _maybe_reduce(a, parts, coords, x0, jnp):
    """pws7: SMC_FIX_TAIL = comma list of element labels (e.g. 'cbc_counts[3],natal.gamma_raw,natal.g_adult') held at their init values."""
    spec = [t.strip() for t in os.environ.get('SMC_FIX_TAIL', '').split(',') if t.strip()]
    if not spec:
        return parts, x0
    x0 = np.asarray(x0, np.float64); labs, ok = element_labels(coords, parts, a, x0.size)
    if not ok:
        raise SystemExit(f'REFUSE (SMC_FIX_TAIL): labels ({len(labs)}) do not cover x ({x0.size})')
    miss = [t for t in spec if t not in labs]
    if miss:
        raise SystemExit(f'REFUSE (SMC_FIX_TAIL): unknown labels {miss}')
    fixed = sorted(labs.index(t) for t in spec); keep = np.array([i for i in range(x0.size) if i not in fixed])
    if int(np.asarray(coords.x0).size) > int(keep.min(initial=10**9)) and any(i < int(np.asarray(coords.x0).size) for i in fixed):
        raise SystemExit('REFUSE (SMC_FIX_TAIL): only tail (non-model) coordinates may be fixed')
    p0 = parts; fv = dict(zip(p0.__code__.co_freevars, (c.cell_contents for c in p0.__closure__)))
    arrays = fv['arrays']; crate = fv.get('crate'); bbl = fv.get('bbl'); ccnt = fv.get('ccnt'); ywg = fv.get('ywg'); nat = fv.get('nat'); spc = fv.get('spc')
    full_j = jnp.asarray(x0); keep_j = jnp.asarray(keep)
    def parts_red(x, e_init=None, arr=None, apc=None):
        _ = (arrays, crate, bbl, ccnt, ywg, nat, spc)          # keep the closure layout build_target / element_labels read
        return p0(full_j.at[keep_j].set(x), e_init, arr, apc)
    parts_red._keep = keep; parts_red._nfull = int(x0.size); parts_red._fixed = fixed
    print(json.dumps(dict(stage='smc_fix_tail', fixed=[labs[i] for i in fixed], fixed_idx=fixed, values=[float(x0[i]) for i in fixed],
                          n_full=int(x0.size), n_sampled=int(keep.size))), flush=True)
    return parts_red, x0[keep]


'''
s = s.replace(b, helper + b)

# 3. apply at both entry points
c = "def worker_entry(a, parts, coords, x0, jax, jnp, *rest):\n"
s = s.replace(c, c + "    parts, x0 = _maybe_reduce(a, parts, coords, x0, jnp)   # pws7\n", 1)
d = "def run_smc(a, parts, coords, x0, jax, jnp, info, sig_cfg, t0):\n    import gc as _gc\n"
assert s.count(d) == 1
s = s.replace(d, d + "    parts, x0 = _maybe_reduce(a, parts, coords, x0, jnp)   # pws7\n")

# 4. tail priors follow the reduction
e = "    _tp = [tuple(float(v) for v in t.split(':')) for t in os.environ.get('HMC_TAIL_PRIOR', '').split(',') if t.strip()]\n"
assert s.count(e) == 1
s = s.replace(e, e + "    if hasattr(parts, '_keep'):   # pws7: drop tail priors on fixed slots, re-index the rest into the reduced vector\n"
                     "        _km = {int(f): r for r, f in enumerate(parts._keep)}\n"
                     "        _tp = [(_km[nc + OFF + int(i)] - nc - OFF, mu, sd) for i, mu, sd in _tp if (nc + OFF + int(i)) in _km]\n")
# nc / OFF are defined before _tp in build_target
i_nc = s.index("    nc = int(np.asarray(coords.x0).size)\n", s.index("def build_target")); i_tp = s.index(e)
assert i_nc < i_tp and s.index("OFF = 0 if FS else 1", s.index("def build_target")) < i_tp
open(dst, "w").write(s); print("wrote", dst)
