set -e
Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/tasks_gpu
for a in SPL0 AMP5 AMP5C; do for s in F HO; do f=$Q/04_SCR_KAJR_${a}_${s}_gpu.task
  sed -i 's#/code_cand7jr5"#/code_cand7jr5fl"#; s#/code_cand7jr5/research/#/code_cand7jr5fl/research/#' $f
  grep -q 'code_cand7jr5fl"' $f && grep -q '^PROG=.*code_cand7jr5fl/research' $f || { echo "TREE SWAP FAILED $f"; exit 1; }
  grep -q 'code_cand7jr5"\|code_cand7jr5/' $f && { echo "OLD TREE LEFT $f"; exit 1; }
done; done
diff <(grep -v '^#' $Q/04_SCR_KAJR_SD05_F_gpu.task) <(grep -v '^#' $Q/04_SCR_KAJR_AMP5_F_gpu.task) | grep '^[<>]' | cut -c1-220
