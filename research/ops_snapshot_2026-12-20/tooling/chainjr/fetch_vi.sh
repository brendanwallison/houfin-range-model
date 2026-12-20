V=/scratch/07980/bwa386/houfin_vi; L=/mnt/e/Datasets/houfin/grid54/sandbox/VI_JR; mkdir -p $L/jr_flow2_s1 $L/jr_mf_s1 $L/jr_mf_s2
g(){ scp -q -o ControlPath=~/.ssh/cm-tacc tacc:$1 $2; }
g $V/ref/JR_mass.npz $L/JR_mass.npz
for f in draws.npz state.pkl result.json trace.jsonl run.log; do g $V/runs/jr_flow2_s1/$f $L/jr_flow2_s1/$f; done
for s in 1 2; do for f in draws.npz state.pkl result.json; do g $V/runs/jr_mf_s$s/$f $L/jr_mf_s$s/$f; done; done
F=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KAJR5_A2F_partial; mkdir -p $F; for f in best_params.npz trace.jsonl; do g /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_A2F_F_gpu/seg1/$f $F/$f; done
ls -la $L $L/jr_flow2_s1 $F
