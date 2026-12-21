cd /mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
for f in log_vs_*.txt; do echo "$f: $(grep -vE 'CUDA|cuda|xla_bridge|Traceback|_check|RuntimeError|^ ' $f | tail -1 | cut -c1-200)"; done
