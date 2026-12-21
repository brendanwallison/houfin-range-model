Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
squeue -u bwa386 -n claude_cpuq -h -t R | grep -q . && { echo "pool running: not editing lane.sh now"; exit 1; }
cp -p $Q/lane.sh $Q/lane.sh.bak_preORDER
python3 - $Q/lane.sh <<'P'
import sys; p = sys.argv[1]; s = open(p).read()
old = 'for tf in $(ls $Q/tasks/*.task 2>/dev/null | sort); do'
new = ('for tf in $(ls $Q/tasks/*.task 2>/dev/null | awk -F/ \'{n=$NF; p=substr(n,1,2); r=(p>="02"&&p<="07")||p=="fc"?0:((p>="08"&&p<="13")||p=="22"?1:2); print r" "$0}\' | sort | cut -d" " -f2); do'
       '   # 11-12: current work (02-07, fc_06) first')
assert s.count(old) == 1, s.count(old); open(p, 'w').write(s.replace(old, new))
P
bash -n $Q/lane.sh && echo ok; grep -n "current work" $Q/lane.sh | cut -c1-200
cd /tmp && for n in 10_L_x 02_DEP_a fc_06_z 05_RP_y 20_F1 03_JF_s1; do echo /q/tasks/$n.task; done | awk -F/ '{n=$NF; p=substr(n,1,2); r=(p>="02"&&p<="07")||p=="fc"?0:((p>="08"&&p<="13")||p=="22"?1:2); print r" "$0}' | sort | cut -d" " -f2
