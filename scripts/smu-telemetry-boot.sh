#!/bin/bash
# Reapply the BC-250 SMU 8-core telemetry fix. Lost on every full reboot / cold power-off
# because the SMU firmware reloads. See Claude memory: cachy-migration.
set -uo pipefail
if [ "$(nproc)" -ne 16 ]; then
  echo "nproc=$(nproc), not 16 -> 6-core/stock layout, nothing to patch"; exit 0
fi
cd /opt/bc250-smu-unlock
for try in 1 2 3; do
  if python3 unlock.py && python3 patcher.py; then exit 0; fi
  echo "attempt $try failed; SMU mailbox may be busy, retrying in 3s" >&2; sleep 3
done
echo "SMU telemetry patch failed after 3 attempts" >&2; exit 1
