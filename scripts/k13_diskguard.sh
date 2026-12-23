#!/bin/bash
# Stop the k13 repair agents if the local disk gets close to full (another user's training shares this disk).
while true; do
  free=$(df --output=avail -k / | tail -1)
  if [ "$free" -lt 800000 ]; then
    pkill -f "wsp_kit.runner.driver job_1124_"; pkill -f "settings .*runs/jobs/job_1124_"
    echo "$(date) disk guard: free ${free} kB, agents stopped" >> runs/k13/diskguard.log; exit 0
  fi
  pgrep -f "wsp_kit.runner.driver job_1124_" > /dev/null || exit 0
  sleep 30
done
