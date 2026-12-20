find /scratch/07980/bwa386/houfin_vi -maxdepth 3 -newer /scratch/07980/bwa386/houfin_vi/ref/PNK_mass.npz -name "*mass*" </dev/null 2>/dev/null | head
ls /scratch/07980/bwa386/houfin_vi/runs/ </dev/null | grep -i jr
ls -la /scratch/07980/bwa386/houfin_vi/runs/jr_mf_s1 /scratch/07980/bwa386/houfin_vi/runs/jr_flow2_s1 </dev/null | grep -v "^d\|launch"
cat /scratch/07980/bwa386/houfin_vi/runs/jr_flow2_s1/result.json </dev/null
grep -o 'VI_MASS=[^ ]*' /work/07980/bwa386/ls6/houfin/research/takeover_claude/hmc/vi_task_jr.sh </dev/null | head -2
