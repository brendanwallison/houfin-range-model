f=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_FINDW05_F_gpu/seg1.md
for i in $(seq 1 120); do [ -s $f ] && { echo ready; exit 0; }; sleep 60; done; echo timeout
