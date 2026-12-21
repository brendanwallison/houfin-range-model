#!/bin/bash
hostname -s; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
for p in $(pgrep -u bwa386 -f laplace_fit); do echo "$p $(tr '\0' '\n' < /proc/$p/environ | grep -E '^CUDA_VISIBLE|^XLA_PYTHON_CLIENT_MEM_FRACTION' | tr '\n' ' ') $(tr '\0' ' ' < /proc/$p/cmdline | grep -o 'out [^ ]*')"; done
free -g | head -2
