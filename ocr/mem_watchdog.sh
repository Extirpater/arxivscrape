#!/usr/bin/env bash
# Stop all paddleocr containers if host MemAvailable drops below the threshold (GB).
TH=${1:-15}
while true; do
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ "$avail" -lt "$TH" ]; then
    ids=$(docker ps -q -f name=paddleocr-)
    [ -n "$ids" ] && docker stop $ids >/dev/null && echo "$(date +%T) WATCHDOG: MemAvailable ${avail}GB < ${TH}GB, stopped paddleocr containers"
  fi
  sleep 1
done
