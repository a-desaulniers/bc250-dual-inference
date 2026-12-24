#!/usr/bin/env bash
# Runs on ONE board: holds the GPU at MHZ and watches that board's temperatures. Whatever ends it (too hot, temperature
# not readable, connection lost, stopped), it first sets the GPU back to 1500 MHz. Started by clock-guard.py.
# Usage: board-guard.sh MHZ GRAPHICS_LIMIT PROCESSOR_LIMIT     (limits in degrees C)
M=$1; EL=$(($2*1000)); CL=$(($3*1000)); why="stopped"
trap '' PIPE; trap 'exit 1' TERM INT HUP
back() {
  trap '' TERM INT HUP
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    cyan-skillfish-performance-mode --fixed-frequency 1500 >/dev/null 2>&1 && { echo "END $why" 2>/dev/null; return; }
    sleep 1
  done
  echo "END $why; COULD NOT SET 1500 MHZ" 2>/dev/null
}
trap back EXIT
for h in /sys/class/hwmon/hwmon*; do case $(cat "$h/name") in amdgpu) E=$h/temp1_input ;; k10temp) C=$h/temp1_input ;; esac; done
readable() { e= c=; { read -r e < "$E"; read -r c < "$C"; } 2>/dev/null; [[ $e =~ ^[0-9]+$ && $c =~ ^[0-9]+$ && $e -gt 5000 && $c -gt 5000 ]]; }
readable || { why="temperature not readable"; exit 1; }
cyan-skillfish-performance-mode --fixed-frequency "$M" >/dev/null 2>&1 || { why="clock could not be set"; exit 1; }
bad=0 hot=0
while :; do
  if readable; then
    bad=0
    echo "T $((e/1000)) $((c/1000))" 2>/dev/null || { why="connection lost"; exit 1; }
    if [ "$e" -ge $EL ] || [ "$c" -ge $CL ]; then hot=$((hot+1)); else hot=0; fi
    [ $hot -ge 2 ] && { why="TOO HOT: graphics $((e/1000)) C, processor $((c/1000)) C"; exit 1; }
  else
    bad=$((bad+1)); [ $bad -ge 3 ] && { why="temperature not readable"; exit 1; }
  fi
  sleep 1
done
