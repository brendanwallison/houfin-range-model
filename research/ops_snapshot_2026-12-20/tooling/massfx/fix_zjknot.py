import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
a = "    meta = np.load(EA / 'cells_meta.npz'); l1 = meta['l1']\n"
assert s.count(a) == 1
b = '''    import os as _os2
    if _os2.environ.get('ZJ_DROP_KNOT'):   # skip the report (cells_meta.npz absent here); save + export, then stop
        torch.save({'state': m.state_dict(), 'cfg': cfg, 'arm': 'field_d', 'args': vars(a)}, od / f'joint_{tag}.pt')
        if a.export:
            E.export(d, m, m.Cr.detach().clone(), a.export, {'design': 'joint whole-span field (zjoint.py), knot dropped', 'drop_knot': _os2.environ['ZJ_DROP_KNOT'],
                                                            'ws': a.ws, 'wc': a.wc, 'lam_e': a.lam_e, 'run_root': str(a.root)})
        (od / f'joint_{tag}.json').write_text(json.dumps({k: res[k] for k in ('bbs_mse', 'sec', 'n')}, indent=1, default=str))
        log(json.dumps({k: res[k] for k in ('bbs_mse', 'sec')}, default=str)); return
'''
s = s.replace(a, b + a)
open(p, 'w', encoding='utf-8').write(s); print('ok')
