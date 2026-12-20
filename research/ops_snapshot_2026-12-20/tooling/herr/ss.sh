S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
P=/home/breallis/houfin/venv/bin/python
cd /mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
$P $S/fixattr/ro_table.py ro_roll_HERRC270_F_seg2.npz ro_roll_FINDW05_F_seg1.npz $S/herr/c270_vs_dw.md "coarse vs FINDW05" > /dev/null
$P $S/fixattr/ro_table.py ro_roll_HERRS50REL_F_seg2.npz ro_roll_FINDW05_F_seg1.npz $S/herr/rel_vs_dw.md "fine vs FINDW05" > /dev/null
echo done
