#!/bin/zsh
# The overnight sequence. One model at a time; each step writes its own log and JSON under data/night/ and a
# failure in one step does not stop the next.
cd "$(dirname "$0")"
mkdir -p data/night
rm -f data/night/DONE
for s in night_cost night_late_build night_launch night_checksum night_baseline night_detect night_lora; do
  echo "$(date '+%H:%M') start $s" >> data/night/progress.log
  uv run python -u $s.py > data/night/$s.log 2>&1
  echo "$(date '+%H:%M') end $s (exit $?)" >> data/night/progress.log
done
date > data/night/DONE
