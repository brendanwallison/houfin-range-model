cd /mnt/e/Datasets/houfin/grid54/sandbox/VI_DWNS
for r in dwns_flow2_s1 dwns_flow2_s2 dwns_mf_s1; do mkdir -p $r; for f in draws.npz labels.json result.json; do scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_vi/runs/$r/$f $r/; done; done
ls -R
