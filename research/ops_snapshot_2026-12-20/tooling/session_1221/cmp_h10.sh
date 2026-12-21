S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
pkill -f -- 'run_pt_VS0H10_s2( |$)'; sleep 1; pgrep -fc 'pt_VS0H10_s2'
cd $S/herr
sed -i "s/('4f_final','HERRC270SPL0K02_F_seg4')\]/('4f_final','HERRC270SPL0K02_F_seg4'),('4f_k1','HERRC270K02VS0K1_F_seg1'),('4f_.1_mid','HERRC270K02VS0H10_F_seg2')]/" ktime4f.py
sed -i "s/('4f_k1','HERRC270K02VS0K1_F_seg1')\]/('4f_k1','HERRC270K02VS0K1_F_seg1'),('4f_.1_mid','HERRC270K02VS0H10_F_seg2')]/" lvprior.py
P=/home/breallis/houfin/venv/bin/python
$P ktime4f.py | sed -n '/occupied 1966-93/,/NON-Plains/p'; $P lvprior.py | tail -6
$P - <<'PY'
import re
for a,s in (('FINDWNS05_F','seg1'),('HERRC270SPL0K02_F','seg4'),('HERRC270K02VS0H10_F','seg2')):
    t=open(f'/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_{a}_gpu/{s}.md').read(); print(a,re.findall(r'\| (disp_real_km_\w+) \| ([\d.]+)',t)[:4])
PY
