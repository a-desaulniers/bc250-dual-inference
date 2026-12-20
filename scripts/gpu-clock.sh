#!/usr/bin/env bash
# Set the GPU clock mode on both BC-250 boards. Run on the main board's host (not in a container).
# Needs cyan-skillfish-governor-smu with D-Bus enabled on both boards, and SSH keys to the second one.
#
# Usage: SECOND_BOARD=user@host gpu-clock.sh <MHz>   lock both GPUs, e.g. 1500
#        SECOND_BOARD=user@host gpu-clock.sh off     back to the governor
#        SECOND_BOARD=user@host gpu-clock.sh status
S=${SECOND_BOARD:?set SECOND_BOARD to user@host of the second board}
case "${1:-}" in
  off) a=(--off) ;; status) a=(--status) ;;
  ''|*[!0-9]*) sed -n '5,7p' "$0"; exit 1 ;;
  *) a=(--fixed-frequency "$1") ;;
esac
echo "main:   $(cyan-skillfish-performance-mode "${a[@]}" 2>&1)"
echo "second: $(ssh "$S" cyan-skillfish-performance-mode "${a[@]}" 2>&1)"
