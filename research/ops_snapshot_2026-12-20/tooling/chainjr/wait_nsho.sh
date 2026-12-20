f=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/heldout/FINDWNS05_HO_rc_rows.npz
for i in $(seq 1 150); do [ -s $f ] && { sleep 20; echo ready; exit 0; }; sleep 60; done; echo timeout
