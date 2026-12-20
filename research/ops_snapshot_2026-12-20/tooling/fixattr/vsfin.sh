D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr; H=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/heldout
for a in "$@"; do /home/breallis/houfin/venv/bin/python $D/ho_cmp_wsl.py ${a}_HO_rc FIN_HO_rc > $H/cmp_${a}_vsFIN.md 2>&1; echo "== $a"; sed -n 1,14p $H/cmp_${a}_vsFIN.md | grep -E '^\| (all|route|2021)|Error|error'; done
