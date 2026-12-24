#!/bin/bash
# Watch chain v4 (Bh/Bu lanes), coverage re-evaluation and the MM data pipeline.
# A runqueue success line reads "failed: []": only a non-empty list or an upper-case FAILED counts.
cd /home/aarnav/attjep
N=$(cat logs/.mm_log_lines)
while true; do
  sleep 60; L=logs/followup_chain4.log
  if grep -q "FIXES_DONE" $L; then echo FIXES_DONE; break; fi
  if ! pgrep -f "followup_chain4" >/dev/null; then echo CHAIN4_DIED; break; fi
  if grep -qE "FAILED|failed: \[[^]]" logs/followup_fixes_bh.log logs/followup_fixes_bu.log logs/reeval_cov.log 2>/dev/null && [ ! -f logs/.fu_fail6 ]; then touch logs/.fu_fail6; echo RUN_FAILED; break; fi
  for ev in BH_DONE BU_DONE; do if grep -q $ev $L && [ ! -f logs/.ev_$ev ]; then touch logs/.ev_$ev; echo $ev; break 2; fi; done
  if grep -q REEVAL_COV_DONE logs/reeval_cov.log && [ ! -f logs/.reeval_done ]; then touch logs/.reeval_done; echo REEVAL_COV_DONE; break; fi
  if tail -n +$((N+1)) logs/mm_full_data.log | grep -qE "MM_DISK_STOP|MM_D_FULL|MM_DOWNLOAD_GAVE_UP|MM_EXTRACT_FAILED|Traceback"; then echo MM_DATA_PROBLEM; break; fi
  if ! pgrep -f "bash scripts/mm_full_data" >/dev/null && ! grep -q MM_FULL_DATA_DONE logs/mm_full_data.log; then echo MM_PIPELINE_STOPPED; break; fi
done
TZ=Asia/Kolkata date
