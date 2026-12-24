#!/usr/bin/env bash
# Full 9x9 training set (29k): for each part, download the zip to D: (if missing), extract to the WSL disk,
# verify, write labels, delete the zip. Stops if C: free space would drop below 25 GB (user condition).
set -u
cd /home/aarnav/attjep
RAW=/mnt/d/memory_maze_raw/9x9
MIN_C=25
PART_GB=10.5
declare -A IDS=([0]=1EdWafDjZG3VUo7CXTERx7fTx4IqWWNvC [1]=1Kyn8seqBiU8drJ8uyS2RSgeefLatUCzi [2]=1FaxOJJu6hbPjkab5dtCu-QWxMVDEcj5T
  [3]=1S6G-knZUG2V0Jhobseb_2-_V5n2jhVMS [4]=1br0-EZfh4aTY5E66_m-PXR9i0v1IA1-8 [5]=17ZGVQ8fGVv9FlEQiLy-j_M9r4NlABY3i
  [6]=10vPLCDjv4AC35TkdwAkgUrrAvAhIQJ9v [7]=1vebIvddC4UG78YSpbGTJlr-Hl1ScZeGV [8]=1KmVoAofGWnwBJ0EqClYqWNBzENMA8riE
  [9]=1N4eiw0DV-HrxWSkhRDmBV6skGTiOUz5B)
free_gb() { df -B1 "$1" | tail -1 | awk '{printf "%.1f", $4/1e9}'; }
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
# wait for the 5k-subset extraction to finish (same files; avoids two writers)
while pgrep -f "pilot_mm.data --split train" >/dev/null; do sleep 30; done
for pass in $(seq 1 25); do
missing=0
for i in 0 1 2 3 4 5 6 7 8 9; do
  part=part$i; zip=$RAW/train-$part.zip
  if [ -f data_mm/9x9/train_labels_$part.npz ]; then log "$part already done"; [ -f "$zip" ] && rm -f "$zip" && log "deleted $zip"; continue; fi
  c=$(free_gb /mnt/c)
  if awk -v c="$c" -v m="$MIN_C" -v p="$PART_GB" 'BEGIN{exit !(c - p < m)}'; then
    log "MM_DISK_STOP before $part: C: free $c GB, extracting would leave < $MIN_C GB"; exit 3; fi
  if [ ! -f "$zip" ]; then
    d=$(free_gb /mnt/d)
    if awk -v d="$d" -v p="$PART_GB" 'BEGIN{exit !(d < p + 0.5)}'; then log "MM_D_FULL before $part: D: free $d GB"; exit 4; fi
    log "download $part (D: free $d GB)"
    for try in 1 2 3; do
      .venv_mm/bin/python -I -m gdown --continue "${IDS[$i]}" -O "$zip" 2>&1 | tr '\r' '\n' | grep -v "%|" | tail -2
      [ -f "$zip" ] && break; log "download retry $try"; sleep 20
    done
    [ -f "$zip" ] || { log "download of $part refused (Drive quota?); will retry next pass"; missing=1; continue; }
  fi
  log "extract $part (C: free $(free_gb /mnt/c) GB)"
  nice -n 15 .venv/bin/python -m pilot_mm.data extract_part --zip "$zip" --part $part --workers 3 --min_free_gb $MIN_C
  rc=$?
  [ $rc -eq 3 ] && { log "MM_DISK_STOP during $part"; exit 3; }
  [ $rc -ne 0 ] && { log "MM_EXTRACT_FAILED $part rc=$rc (zip kept)"; exit 6; }
  rm -f "$zip" && log "verified and deleted $zip (D: free $(free_gb /mnt/d) GB, C: free $(free_gb /mnt/c) GB)"
done
[ $missing -eq 0 ] && break
log "pass $pass: some parts still missing; next try in 1 h"
sleep 3600
done
[ $missing -ne 0 ] && { log "MM_DOWNLOAD_GAVE_UP after 25 passes: $(ls data_mm/9x9/train | wc -l) trajectories"; exit 5; }
log "MM_FULL_DATA_DONE: $(ls data_mm/9x9/train | wc -l) trajectories, C: free $(free_gb /mnt/c) GB"
