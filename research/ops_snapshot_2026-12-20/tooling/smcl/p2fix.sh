cd /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
cp plan2.py plan2.py.bak_1220c
python3 - <<'PY'
p='plan2.py'; s=open(p).read()
s=s.replace("(q.get('gradient_l2', 0) > 1000 or","(q.get('gradient_l2', 0) > (100 if KAJR else 1000) or")
s=s.replace("(r.get('gradient_l2', 0) > 1000 or","(r.get('gradient_l2', 0) > (100 if KAJR else 1000) or")
s=s.replace("if last_stall and stalled < 4 and tot < MAX: open(f'{R}/perturb_next', 'w').write(str(10 + stalled))",
            "if last_stall and stalled < CAP and tot < MAX: open(f'{R}/perturb_next', 'w').write(str(10 + 100 * (sum(map(ord, os.path.basename(R))) % 97) + stalled))")
s=s.replace("(not last_stall or stalled >= 4)):\n        print('DONE', f'{last}/best_params.npz', 0, last, tot); sys.exit()",
            "(not last_stall or stalled >= CAP)):\n        print('DONE', f'{BEST}/best_params.npz', 0, BEST, tot); sys.exit()")
s=s.replace("    stalled = 0\n","    stalled = 0\n    CAP = 8 if KAJR else 4\n    # 12-20: knife-edge surfaces -> perturbed hops can land higher; resume from / report the LOWEST-objective segment\n    _ob = {s_: json.load(open(f'{s_}/result.json'))['objective'] for s_ in segs if os.path.exists(f'{s_}/result.json') and os.path.exists(f'{s_}/best_params.npz')}\n    BEST = min(_ob, key=_ob.get) if (KAJR and _ob) else last\n")
s=s.replace("init = INIT\nfor s in reversed(segs):\n    if os.path.exists(f'{s}/best_params.npz'): init = f'{s}/best_params.npz'; break",
            "init = INIT\nfor s in reversed(segs):\n    if os.path.exists(f'{s}/best_params.npz'): init = f'{s}/best_params.npz'; break\nif KAJR and last and os.path.exists(f'{last}/result.json') and 'BEST' in dir() and os.path.exists(f'{BEST}/best_params.npz'): init = f'{BEST}/best_params.npz'")
open(p,'w').write(s)
PY
python3 -c "import ast;ast.parse(open('plan2.py').read());print('syntax ok')"
diff plan2.py.bak_1220c plan2.py | head -40
SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
for t in HERRC270SPL0K02_F HERRC270SPL0K02M1_F HERRC270SPL0K02M2_F HERRC270S10_F HERRC270SPL0_F; do echo "$t: $(python3 plan2.py $SCR/04_SCR_KAJR_${t}_gpu 3000 X)"; ls $SCR/04_SCR_KAJR_${t}_gpu/perturb_next 2>/dev/null && cat $SCR/04_SCR_KAJR_${t}_gpu/perturb_next; done
