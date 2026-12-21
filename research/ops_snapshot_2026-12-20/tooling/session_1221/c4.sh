J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
for t in VIDWNS_MF3 VIH_HERRS50REL_MF1 VIH_HERRS50_PREP; do rm -rf $J/locks/04_SCR_KAJR_${t}_gpu; done
for a in HERRS50REL HERRS50 HERRS50LO; do echo VIH_${a}_PREP > $J/dep_VIH_${a}_MF1; done
cp $J/roll.sh $J/roll.sh.bak_1219i
python3 - <<'P'
p='/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/roll.sh'
s=open(p).read()
old='      mkdir $J/locks/$t 2>/dev/null || continue\n'
new='      if [ -d $J/locks/$t ]; then oj=$(awk \'{print $1}\' $J/locks/$t/who 2>/dev/null); [ -n "$oj" ] && ! squeue -h -t R -j $oj 2>/dev/null | grep -q . && rm -rf $J/locks/$t; fi   # 12-19: reclaim locks of ended jobs\n'+old
assert s.count(old)==1; s=s.replace(old,new); open(p,'w').write(s)
P
bash -n $J/roll.sh && echo roll ok
ls $J/locks
ssh -n c301-003 "pgrep -f 'h_HERRS50_mf_s1' -a | cut -c1-150; pkill -f 'VI_DIR=.*h_HERRS50_mf_s1' ; ps -eo pid,args | grep -E 'vi_task_herr.sh mf 1 HERRS50 |h_HERRS50_mf' | grep -v grep | cut -c1-160"
