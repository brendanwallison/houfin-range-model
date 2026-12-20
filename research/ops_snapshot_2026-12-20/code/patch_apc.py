"""patch_apc 12-11: natal adult-departure constants (nat['adult_pa']) are computed from the --init state and frozen per run.
HOUFIN_NATAL_APC_SAVE=<npz>: write the constants computed at the init state. HOUFIN_NATAL_APC_LOAD=<npz>: use those constants
instead of recomputing (so an SMC started away from the locked optimum keeps the locked target). Both unset -> unchanged."""
import sys
p = sys.argv[1]; s = open(p).read()
a = "        nat['adult_pa'] = jnp.asarray(nat['NLK'].adult_departure_constants(_trn, nat['cache'], nat['T'], nat['sel'], t_offset=a.natal_t_offset))\n"
b = a + ("        if os.environ.get('HOUFIN_NATAL_APC_SAVE'):   # patch_apc 12-11\n"
         "            np.savez(os.environ['HOUFIN_NATAL_APC_SAVE'], adult_pa=np.asarray(nat['adult_pa'], np.float64), init=str(a.init))\n"
         "        if os.environ.get('HOUFIN_NATAL_APC_LOAD'):   # patch_apc 12-11\n"
         "            _apl = np.asarray(np.load(os.environ['HOUFIN_NATAL_APC_LOAD'])['adult_pa'], np.float64)\n"
         "            if _apl.shape != tuple(np.shape(nat['adult_pa'])):\n"
         "                raise SystemExit(f'REFUSE: HOUFIN_NATAL_APC_LOAD shape {_apl.shape} != {np.shape(nat[\"adult_pa\"])}')\n"
         "            print(json.dumps(dict(stage='natal_apc_load', file=os.environ['HOUFIN_NATAL_APC_LOAD'], computed_mean=float(np.mean(np.asarray(nat['adult_pa']))), loaded_mean=float(_apl.mean()))), flush=True)\n"
         "            nat['adult_pa'] = jnp.asarray(_apl)\n")
assert s.count(a) == 1, s.count(a); s = s.replace(a, b)
open(p, 'w').write(s); print('patched')
