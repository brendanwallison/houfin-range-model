squeue -u bwa386 -h -o "%.10i %.14j %.8T %.10M %.10L"; tail -3 /scratch/07980/bwa386/houfin_vi/vi.log
for r in jr_mf_s1 jr_mf_s2; do grep '"stage": "advi"' /scratch/07980/bwa386/houfin_vi/runs/$r/trace.jsonl 2>/dev/null | tail -1 | cut -c1-220; done
ls /scratch/07980/bwa386/houfin_cpuq/SCR/ | grep KAJR_HO; L=$(ls -t /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HO_gpu/seg*.log 2>/dev/null | head -1); [ -n "$L" ] && grep '"iteration"' $L | tail -1 | cut -c1-80
