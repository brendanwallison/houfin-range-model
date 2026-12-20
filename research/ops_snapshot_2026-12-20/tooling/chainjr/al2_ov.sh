B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
python3 $B/runs/jr/mk_al2_tacc.py </dev/null
sed -i "2s/.*/# runs ON c304-001 inside job 3677985: doubled-Allee refit on GPU 1 (lock 1), logs to chain.log/" $B/runs/jr/al2_node.sh; sed -n 2p $B/runs/jr/al2_node.sh
