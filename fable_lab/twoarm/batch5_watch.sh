#!/usr/bin/env bash
# Ends (so that whoever started it is told) when the batch wants the keeper, has finished, or N more episodes are done.
#   bash fable_lab/twoarm/batch5_watch.sh <batch dir> [N=6]
B=$1
N=${2:-6}
n0=$(wc -l < "$B/status.jsonl" 2>/dev/null || echo 0)
while true; do
  if [ -f "$B/WAITING" ] && { ! grep -q "model server down" "$B/WAITING" 2>/dev/null || [ $SECONDS -gt 600 ]; }; then
    echo "WAITING: $(cat "$B/WAITING")"; break
  fi
  if [ -f "$B/FINISHED" ]; then echo "FINISHED"; break; fi
  n=$(wc -l < "$B/status.jsonl" 2>/dev/null || echo 0)
  if [ $((n - n0)) -ge "$N" ]; then echo "$N more episodes done"; break; fi
  sleep 15
done
echo "--- status"
cut -c1-330 "$B/status.jsonl" 2>/dev/null | tail -8
echo "--- log"
tail -6 "$B/batch.log"
