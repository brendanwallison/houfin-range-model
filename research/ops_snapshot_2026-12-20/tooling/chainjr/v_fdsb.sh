OVD=/work/07980/bwa386/ls6/houfin/research/takeover_claude/refit1202/finch/scr/ov
grep -o '"sev_field_budget": [0-9.]*' $OVD/OV_SCR_ddLw_c22_litad100_*KA_mv_FP_jr_findwsb.json
diff $OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_fin.json $OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_findwsb.json
