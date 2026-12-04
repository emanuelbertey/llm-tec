#!/bin/zsh
# Runs once the overnight sequence has finished.
cd "$(dirname "$0")"
while [ ! -f data/night/DONE ]; do sleep 30; done
echo "$(date '+%H:%M') start night_multi" >> data/night/progress.log
uv run python -u night_multi.py > data/night/night_multi.log 2>&1
echo "$(date '+%H:%M') end night_multi (exit $?)" >> data/night/progress.log
date > data/night/ALLDONE
