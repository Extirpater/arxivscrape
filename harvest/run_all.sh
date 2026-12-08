#!/usr/bin/env bash
# Start (or resume) every metadata harvester as a detached background job. Safe to re-run:
# harvesters that are already running are skipped, and finished work is not downloaded again.
cd "$(dirname "$0")/.."
mkdir -p logs

start() {
  local name=$1; shift
  if pgrep -f "harvest.py $*" >/dev/null; then
    echo "$name: already running"
    return
  fi
  setsid nohup python3 harvest/harvest.py "$@" >>"logs/$name.log" 2>&1 < /dev/null &
  echo "$name: started (pid $!) -> logs/$name.log"
}

start arxiv    arxiv
start biorxiv  rxiv --server biorxiv --workers 2
start medrxiv  rxiv --server medrxiv --workers 1
start crossref crossref
