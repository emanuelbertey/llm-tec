#!/bin/zsh
# side track, in order (one model at a time): pick the port, check the two-stage edit, rerun the self-call test, then 10 disks with the final patch
cd "$(dirname "$0")"
uv run python -u explore7.py > data/explore7.log 2>&1
uv run python -u test_graft2.py 160 > data/test_graft2.log 2>&1
uv run python -u selfcall.py --graft2 --edited-only > data/selfcall_graft2.log 2>&1
uv run python -u wi.py hanoi 10 > data/wi_hanoi10.log 2>&1
