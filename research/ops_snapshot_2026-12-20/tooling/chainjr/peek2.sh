tail -4 /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/chain.log </dev/null
for r in jr_mf_s1 jr_mf_s2; do echo "== $r"; ls /scratch/07980/bwa386/houfin_vi/runs/$r </dev/null | tr '\n' ' '; echo; f=$(ls -t /scratch/07980/bwa386/houfin_vi/runs/$r/*.log /scratch/07980/bwa386/houfin_vi/runs/$r/*.jsonl 2>/dev/null | head -1); [ -n "$f" ] && tail -c 400 "$f" </dev/null; echo; done
nvidia-smi 2>/dev/null | head -1
