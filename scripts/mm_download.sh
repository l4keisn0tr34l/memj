#!/usr/bin/env bash
cd /mnt/d/memory_maze_raw/9x9
for pair in "eval.zip 18YPeLnu_TkVx7r4mZjeQ9gSMPEI-jtiP" "train-part0.zip 1EdWafDjZG3VUo7CXTERx7fTx4IqWWNvC" "train-part1.zip 1Kyn8seqBiU8drJ8uyS2RSgeefLatUCzi"; do
  set -- $pair
  echo "[$(date -u +%H:%M:%S)] start $1"
  /home/aarnav/attjep/.venv_mm/bin/python -I -m gdown --continue "$2" -O "$1" 2>&1 | tr '\r' '\n' | grep -v "%|" | tail -3
  ls -la "$1"
done
echo "[$(date -u +%H:%M:%S)] MM_DOWNLOAD_DONE"
