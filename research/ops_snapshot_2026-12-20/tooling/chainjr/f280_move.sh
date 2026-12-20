B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr
srun -p gpu-a100 -A DEB23008 --jobid=3677985 --overlap -t 0:03:00 -N1 -n1 bash -c 'for p in $(pgrep -f "f280_node.sh"); do kill $p; done; sleep 2; pgrep -fa f280_node.sh; ls '$B'/runs/gpuq | grep mvlock_c304' </dev/null
sed -e 's/waits for GPU 1 (doubled-Allee refit) to free, then founders-280 refit on GPU 1/founders-280 refit on GPU 2 (moved from the GPU 1 queue when the free-Allee refit finished)/; s/mvlock_${me}_1/mvlock_${me}_2/g; s/GPU1/GPU2/g; s/CUDA_VISIBLE_DEVICES=1/CUDA_VISIBLE_DEVICES=2/' $J/f280_node.sh > $J/f280_node2.sh; grep -E "mvlock|CUDA|jlog" $J/f280_node2.sh
setsid nohup srun -p gpu-a100 -A DEB23008 --jobid=3677985 --overlap -t 5:05:00 -N1 -n1 bash $J/f280_node2.sh > $J/f280_node2.out 2>&1 < /dev/null &
sleep 45; tail -3 $J/chain.log </dev/null
