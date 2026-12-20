Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/tasks_gpu
for k in '^DATA=' '^export CODE=' '^EXTRA=' '^PROG='; do
  a=$(grep "$k" $Q/04_SCR_KAJR_SD05_F_gpu.task | tr ' ' '\n' | sort | md5sum); b=$(grep "$k" $Q/04_SCR_KAJR_AMP5_F_gpu.task | tr ' ' '\n' | sort | md5sum)
  echo "$k same-as-SD05: $([ "$a" = "$b" ] && echo yes || echo NO)"
done
diff <(grep '^EXTRA=' $Q/04_SCR_KAJR_SD05_F_gpu.task | tr ' ' '\n') <(grep '^EXTRA=' $Q/04_SCR_KAJR_AMP5_F_gpu.task | tr ' ' '\n')
diff <(grep '^export CODE=' $Q/04_SCR_KAJR_SD05_F_gpu.task | tr ' ' '\n') <(grep '^export CODE=' $Q/04_SCR_KAJR_AMP5_F_gpu.task | tr ' ' '\n')
