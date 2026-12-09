#!/usr/bin/env bash
# Runs the counter on every test clip and prints the total count per clip.
# Expected: clip0 = 0 (empty belt), clips 1-6 = 5 objects each.
cd "$(dirname "$0")"
mkdir -p output
for c in videos/clip*.mp4; do
  name=$(basename "$c" .mp4)
  start=0
  [ "$name" = "clip0" ] && start=8      # first 8 s of clip0: camera still being placed
  res=$(python3 conveyor_counter.py --video "$c" --out "output/${name}_out.mp4" \
        --csv "output/${name}.csv" --start $start | grep "total count")
  echo "$name: $res"
done
