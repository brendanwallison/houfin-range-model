cd /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/4fn/4fn_i1
# per GPU: idle-minute runs since 2026/12/27 05:00 (samples at 0% util), and when each idle stretch began
awk -F', ' '$1>="2026/12/27 05" {g=$2; u=$4+0; t=substr($1,12,5); if(u==0){if(!(g in s)) s[g]=t; n[g]++} else { if(g in s){ if(n[g]>=3) printf "gpu%s idle %s-%s (%d samples)\n", g, s[g], t, n[g]; delete s[g]; n[g]=0 } } } END{for(g in s) printf "gpu%s idle since %s (%d samples, ongoing)\n", g, s[g], n[g]}' gpumem_1798258113.csv
awk -F', ' 'NR>1{print substr($1,1,19)}' gpumem_1798258113.csv | tail -2
