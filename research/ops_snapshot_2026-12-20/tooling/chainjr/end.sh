tail -8 /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/chain.log </dev/null
squeue -u bwa386 -h -o "%.10i %.16j %.8T %.10L" </dev/null; sacct -j 3677985 -X -o JobID,State,End,Elapsed </dev/null
ls -la --time-style=+%H:%M /scratch/07980/bwa386/houfin_vi/runs/jr_flow2_s1/ </dev/null | tail -8
tail -1 /scratch/07980/bwa386/houfin_vi/runs/jr_flow2_s1/run.log </dev/null | cut -c1-250
R=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_A2F_F_gpu/seg1; ls $R </dev/null; tail -1 $R/trace.jsonl </dev/null | cut -c1-90; tail -3 /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/a2f_node.out </dev/null
ls -la /scratch/07980/bwa386/houfin_vi/ref/ </dev/null | tail -4
