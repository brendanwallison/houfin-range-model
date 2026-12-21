#!/bin/bash
# interleave.sh (coordinator 11-12 ~22:00): alternate 02_DEP and 02_LK pending GPU scripts; order key a_00I<NN>_<task>.sh sorts first
Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; G=$Q/../gpuq
undone() { for b in $(ls $G/pending | grep -E "$1" | sort); do t=$(echo $b | sed -E 's/^(a_00I[0-9]+_|[a-z]_)//; s/\.sh$//'); [ -e $Q/done/$t ] && { mv $G/pending/$b $G/deferred/done_$b; continue; }; echo "$b $t"; done; }
# DEP priority: v1 J200 V1-V4 + no-natal V4 fits, then remaining J200, then J330, then J110
dep=$( { undone '02_DEP_' | awk '{t=$2; k=9; if (t ~ /^02_DEP_v1_V[1-4]/ || t ~ /nonatal/) k=1; else if (t !~ /_J(110|330)_/) k=2; else if (t ~ /_J330_/) k=3; else if (t ~ /_J110_/) k=4; print k" "$0}' | sort -k1,1n -k3 | cut -d" " -f2-; } )
# LK priority: ladder order letters (b,c,...) = the learnk agent's order (J200 L1 rungs first), then the fixed comparators
lk=$( { undone '02_LK_' | awk '{t=$2; k=(t ~ /LADDER/)?1:2; print k" "$0}' | sort -k1,1n -k3 | cut -d" " -f2-; } )
i=1; mapfile -t D <<< "$dep"; mapfile -t L <<< "$lk"; n=${#D[@]}; [ ${#L[@]} -gt $n ] && n=${#L[@]}
for ((j=0; j<n; j++)); do
  for e in "${D[j]}" "${L[j]}"; do [ -n "$e" ] || continue; set -- $e; b=$1; t=$2
    nb=$(printf 'a_00I%02d_%s.sh' $i $t); [ "$b" = "$nb" ] || mv $G/pending/$b $G/pending/$nb; i=$((i+1)); done
done
ls $G/pending | sort | head -32; echo "pending $(ls $G/pending | wc -l)"
